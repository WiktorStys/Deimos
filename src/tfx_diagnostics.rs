use std::collections::{BTreeMap, BTreeSet};

use anyhow::ensure;
use deimos_data::tfx::{ShaderStage, scope::SScope, technique::STechnique};
use deimos_render::tfx::expression_vm::opcodes::{Opcode, OpcodeIterator};
use tiger_parse::PackageManagerExt;
use tiger_pkg::{TagHash, package_manager};

const SCOPE_TYPE_ID: u32 = 0x808031DC;
const TECHNIQUE_TYPE_ID: u32 = 0x808031D8;
const BYTE_WINDOW_RADIUS: usize = 8;
const MAX_PARSE_ERROR_SAMPLES: usize = 8;
const MAX_FOCUS_TRANSITIONS: usize = 12;

#[derive(Clone, Debug)]
struct InstructionSummary {
    offset: usize,
    opcode: Opcode,
    bytes: String,
}

#[derive(Debug)]
enum DecodeOutcome {
    Decoded,
    UnsupportedOpcode {
        opcode: u8,
        offset: usize,
        previous: Option<InstructionSummary>,
        window_offset: usize,
        window: String,
    },
    TruncatedInstruction {
        opcode: Opcode,
        offset: usize,
        expected_size: usize,
        available_size: usize,
        previous: Option<InstructionSummary>,
        window_offset: usize,
        window: String,
    },
}

#[derive(Clone, Copy, Debug, Default)]
struct FocusCounts {
    push_const_vec4: usize,
    push_extern_input_float: usize,
    merge3_1: usize,
}

#[derive(Default)]
struct DecodePatterns {
    focus_counts: FocusCounts,
    focus_transitions: BTreeMap<(u8, u8), usize>,
}

struct ExpressionReport {
    resource_id: String,
    tag: TagHash,
    stage: ShaderStage,
    bytecode_len: usize,
    outcome: DecodeOutcome,
    patterns: DecodePatterns,
}

pub fn run(detail_limit: usize) -> anyhow::Result<()> {
    ensure!(
        detail_limit > 0,
        "TFX diagnostic limit must be greater than zero"
    );

    let manager = package_manager();
    let mut scope_tags = manager.get_all_by_reference(SCOPE_TYPE_ID);
    let mut technique_tags = manager.get_all_by_reference(TECHNIQUE_TYPE_ID);
    scope_tags.sort_by_key(|(tag, _)| tag.0);
    technique_tags.sort_by_key(|(tag, _)| tag.0);

    let mut reports = Vec::new();
    let mut parse_errors = Vec::new();
    let mut parse_error_count = 0usize;
    let mut empty_stages = 0usize;

    for (tag, _) in &scope_tags {
        let scope = match manager.read_tag_struct::<SScope>(*tag) {
            Ok(scope) => scope,
            Err(error) => {
                record_parse_error(
                    &mut parse_error_count,
                    &mut parse_errors,
                    format!("scope tag={tag}: {error:#}"),
                );
                continue;
            }
        };
        let scope_name = scope.name.0.to_string();
        for (stage_data, stage) in scope.iter_stages() {
            let bytecode = &stage_data.core.bytecode;
            if bytecode.is_empty() {
                empty_stages += 1;
                continue;
            }

            reports.push(analyze_expression(
                format!("scope={scope_name} tag={tag}"),
                *tag,
                stage,
                bytecode,
            ));
        }
    }

    for (tag, _) in &technique_tags {
        let technique = match manager.read_tag_struct::<STechnique>(*tag) {
            Ok(technique) => technique,
            Err(error) => {
                record_parse_error(
                    &mut parse_error_count,
                    &mut parse_errors,
                    format!("technique tag={tag}: {error:#}"),
                );
                continue;
            }
        };
        let technique_name = manager
            .get_tag_name(*tag)
            .unwrap_or_else(|| tag.to_string());
        for (stage, stage_data) in technique.all_shaders() {
            let bytecode = &stage_data.core.bytecode;
            if bytecode.is_empty() {
                empty_stages += 1;
                continue;
            }

            reports.push(analyze_expression(
                format!(
                    "technique={technique_name} tag={tag} shader={}",
                    stage_data.shader
                ),
                *tag,
                stage,
                bytecode,
            ));
        }
    }

    report_results(
        &reports,
        scope_tags.len(),
        technique_tags.len(),
        empty_stages,
        parse_error_count,
        &parse_errors,
        detail_limit,
        manager.version,
        manager.platform,
    );

    Ok(())
}

fn record_parse_error(total: &mut usize, samples: &mut Vec<String>, message: String) {
    *total += 1;
    if samples.len() < MAX_PARSE_ERROR_SAMPLES {
        samples.push(message);
    }
}

fn analyze_expression(
    resource_id: String,
    tag: TagHash,
    stage: ShaderStage,
    bytecode: &[u8],
) -> ExpressionReport {
    let (outcome, patterns) = decode(bytecode);
    ExpressionReport {
        resource_id,
        tag,
        stage,
        bytecode_len: bytecode.len(),
        outcome,
        patterns,
    }
}

fn decode(bytecode: &[u8]) -> (DecodeOutcome, DecodePatterns) {
    let mut patterns = DecodePatterns::default();
    let mut previous: Option<InstructionSummary> = None;
    let mut offset = 0usize;

    for instruction in OpcodeIterator::new(bytecode) {
        let (opcode, operands) = match instruction {
            Ok(instruction) => instruction,
            Err(_) => {
                let window_offset = offset.saturating_sub(BYTE_WINDOW_RADIUS);
                let window_end = offset
                    .saturating_add(BYTE_WINDOW_RADIUS + 1)
                    .min(bytecode.len());
                return (
                    DecodeOutcome::UnsupportedOpcode {
                        opcode: bytecode[offset],
                        offset,
                        previous,
                        window_offset,
                        window: format_bytes(&bytecode[window_offset..window_end]),
                    },
                    patterns,
                );
            }
        };

        let instruction_size = opcode.size();
        let available_size = 1 + operands.len();
        if available_size < instruction_size {
            let window_offset = offset.saturating_sub(BYTE_WINDOW_RADIUS);
            let window_end = offset
                .saturating_add(BYTE_WINDOW_RADIUS + 1)
                .min(bytecode.len());
            return (
                DecodeOutcome::TruncatedInstruction {
                    opcode,
                    offset,
                    expected_size: instruction_size,
                    available_size,
                    previous,
                    window_offset,
                    window: format_bytes(&bytecode[window_offset..window_end]),
                },
                patterns,
            );
        }

        if opcode == Opcode::PushConstVec4 {
            patterns.focus_counts.push_const_vec4 += 1;
        } else if opcode == Opcode::PushExternInputFloat {
            patterns.focus_counts.push_extern_input_float += 1;
        } else if opcode == Opcode::Merge3_1 {
            patterns.focus_counts.merge3_1 += 1;
        }

        if let Some(previous_instruction) = &previous
            && (is_focus_opcode(previous_instruction.opcode) || is_focus_opcode(opcode))
        {
            *patterns
                .focus_transitions
                .entry((previous_instruction.opcode as u8, opcode as u8))
                .or_default() += 1;
        }

        let next_offset = offset + instruction_size;
        previous = Some(InstructionSummary {
            offset,
            opcode,
            bytes: format_bytes(&bytecode[offset..next_offset]),
        });
        offset = next_offset;
    }

    (DecodeOutcome::Decoded, patterns)
}

fn is_focus_opcode(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::PushConstVec4 | Opcode::PushExternInputFloat | Opcode::Merge3_1
    )
}

fn format_bytes(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|byte| format!("{byte:02X}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn report_results(
    reports: &[ExpressionReport],
    scope_tag_count: usize,
    technique_tag_count: usize,
    empty_stage_count: usize,
    parse_error_count: usize,
    parse_errors: &[String],
    detail_limit: usize,
    version: tiger_pkg::GameVersion,
    platform: tiger_pkg::PackagePlatform,
) {
    let decoded_count = reports
        .iter()
        .filter(|report| matches!(report.outcome, DecodeOutcome::Decoded))
        .count();
    let unsupported_count = reports
        .iter()
        .filter(|report| matches!(report.outcome, DecodeOutcome::UnsupportedOpcode { .. }))
        .count();
    let truncated_count = reports
        .iter()
        .filter(|report| matches!(report.outcome, DecodeOutcome::TruncatedInstruction { .. }))
        .count();
    let mut unsupported_opcodes = BTreeMap::<u8, (usize, BTreeSet<u32>)>::new();
    for report in reports {
        if let DecodeOutcome::UnsupportedOpcode { opcode, .. } = report.outcome {
            let (expression_count, tags) = unsupported_opcodes.entry(opcode).or_default();
            *expression_count += 1;
            tags.insert(report.tag.0);
        }
    }
    let unsupported_summary = unsupported_opcodes
        .into_iter()
        .map(|(opcode, (expression_count, tags))| (opcode, (expression_count, tags.len())))
        .collect::<BTreeMap<_, _>>();

    tracing::info!(
        package_version = ?version,
        platform = ?platform,
        scope_tags = scope_tag_count,
        technique_tags = technique_tag_count,
        nonempty_expressions = reports.len(),
        iterator_decoded = decoded_count,
        unsupported_opcodes = unsupported_count,
        truncated_instructions = truncated_count,
        empty_stages = empty_stage_count,
        tag_parse_errors = parse_error_count,
        detail_limit,
        "TFX expression diagnostic summary"
    );
    tracing::info!(
        first_unsupported_by_opcode = ?unsupported_summary,
        "First unsupported opcode counts (expression streams, distinct tags)"
    );

    report_focus_patterns(reports, true);
    report_focus_patterns(reports, false);

    let selected = select_reports(reports, detail_limit);
    for report in &selected {
        report_expression(report);
    }
    tracing::info!(
        detailed_rows = selected.len(),
        omitted_rows = reports.len().saturating_sub(selected.len()),
        "TFX expression detail rows"
    );

    for error in parse_errors {
        tracing::warn!(error = %error, "Failed to parse TFX tag during diagnostics");
    }
    if parse_error_count > parse_errors.len() {
        tracing::warn!(
            omitted_parse_errors = parse_error_count - parse_errors.len(),
            "Additional TFX tag parse errors omitted"
        );
    }
}

fn report_focus_patterns(reports: &[ExpressionReport], decoded: bool) {
    let mut counts = FocusCounts::default();
    let mut transitions = BTreeMap::<(u8, u8), usize>::new();
    for report in reports {
        if matches!(report.outcome, DecodeOutcome::Decoded) != decoded {
            continue;
        }
        counts.push_const_vec4 += report.patterns.focus_counts.push_const_vec4;
        counts.push_extern_input_float += report.patterns.focus_counts.push_extern_input_float;
        counts.merge3_1 += report.patterns.focus_counts.merge3_1;
        for (pair, count) in &report.patterns.focus_transitions {
            *transitions.entry(*pair).or_default() += count;
        }
    }

    tracing::info!(
        group = if decoded { "iterator_decoded" } else { "failed_before_end" },
        push_const_vec4 = counts.push_const_vec4,
        push_extern_input_float = counts.push_extern_input_float,
        merge3_1 = counts.merge3_1,
        adjacent_focus_patterns = %format_transitions(&transitions),
        "TFX focus opcode comparison"
    );
}

fn format_transitions(transitions: &BTreeMap<(u8, u8), usize>) -> String {
    let mut frequent = transitions.iter().collect::<Vec<_>>();
    frequent.sort_by(|(left_pair, left_count), (right_pair, right_count)| {
        right_count
            .cmp(left_count)
            .then_with(|| left_pair.cmp(right_pair))
    });

    let omitted = frequent.len().saturating_sub(MAX_FOCUS_TRANSITIONS);
    frequent
        .into_iter()
        .take(MAX_FOCUS_TRANSITIONS)
        .map(|((left, right), count)| {
            format!("{} -> {}: {count}", opcode_name(*left), opcode_name(*right))
        })
        .chain((omitted > 0).then(|| format!("... {omitted} more patterns")))
        .collect::<Vec<_>>()
        .join(", ")
}

fn opcode_name(byte: u8) -> String {
    match Opcode::try_from(byte) {
        Ok(opcode) => format!("{opcode:?}"),
        Err(_) => format!("0x{byte:02X}"),
    }
}

fn select_reports(reports: &[ExpressionReport], limit: usize) -> Vec<&ExpressionReport> {
    let mut indices = Vec::new();
    let first_zero_failure = reports.iter().position(|report| {
        matches!(
            report.outcome,
            DecodeOutcome::UnsupportedOpcode { opcode: 0, .. }
        )
    });
    let first_failure = reports
        .iter()
        .position(|report| !matches!(report.outcome, DecodeOutcome::Decoded));
    let first_success = reports
        .iter()
        .position(|report| matches!(report.outcome, DecodeOutcome::Decoded));

    for index in [first_zero_failure, first_failure, first_success]
        .into_iter()
        .flatten()
    {
        if !indices.contains(&index) && indices.len() < limit {
            indices.push(index);
        }
    }
    for (index, report) in reports.iter().enumerate() {
        if !matches!(report.outcome, DecodeOutcome::Decoded)
            && !indices.contains(&index)
            && indices.len() < limit
        {
            indices.push(index);
        }
    }
    for (index, report) in reports.iter().enumerate() {
        if matches!(report.outcome, DecodeOutcome::Decoded)
            && !indices.contains(&index)
            && indices.len() < limit
        {
            indices.push(index);
        }
    }

    indices.into_iter().map(|index| &reports[index]).collect()
}

fn report_expression(report: &ExpressionReport) {
    let focus_counts = format!(
        "PushConstVec4={}, PushExternInputFloat={}, Merge3_1={}",
        report.patterns.focus_counts.push_const_vec4,
        report.patterns.focus_counts.push_extern_input_float,
        report.patterns.focus_counts.merge3_1,
    );
    let focus_transitions = format_transitions(&report.patterns.focus_transitions);

    match &report.outcome {
        DecodeOutcome::Decoded => tracing::info!(
            resource_id = %report.resource_id,
            tag = %report.tag,
            stage = ?report.stage,
            bytecode_len = report.bytecode_len,
            focus_counts = %focus_counts,
            focus_transitions = %focus_transitions,
            status = "iterator_decoded",
            "TFX expression"
        ),
        DecodeOutcome::UnsupportedOpcode {
            opcode,
            offset,
            previous,
            window_offset,
            window,
        } => tracing::info!(
            resource_id = %report.resource_id,
            tag = %report.tag,
            stage = ?report.stage,
            bytecode_len = report.bytecode_len,
            first_unsupported_opcode = %format!("0x{opcode:02X}"),
            byte_offset = offset,
            previous_instruction = %format_instruction(previous.as_ref()),
            byte_window_offset = window_offset,
            byte_window = %window,
            focus_counts = %focus_counts,
            focus_transitions = %focus_transitions,
            status = "unsupported_opcode",
            "TFX expression"
        ),
        DecodeOutcome::TruncatedInstruction {
            opcode,
            offset,
            expected_size,
            available_size,
            previous,
            window_offset,
            window,
        } => tracing::info!(
            resource_id = %report.resource_id,
            tag = %report.tag,
            stage = ?report.stage,
            bytecode_len = report.bytecode_len,
            truncated_opcode = ?opcode,
            byte_offset = offset,
            expected_instruction_size = expected_size,
            available_instruction_size = available_size,
            previous_instruction = %format_instruction(previous.as_ref()),
            byte_window_offset = window_offset,
            byte_window = %window,
            focus_counts = %focus_counts,
            focus_transitions = %focus_transitions,
            status = "truncated_instruction",
            "TFX expression"
        ),
    }
}

fn format_instruction(instruction: Option<&InstructionSummary>) -> String {
    match instruction {
        Some(instruction) => format!(
            "0x{:X} {:?} [{}]",
            instruction.offset, instruction.opcode, instruction.bytes
        ),
        None => "none".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::{DecodeOutcome, decode};
    use deimos_render::tfx::expression_vm::opcodes::Opcode;

    #[test]
    fn push_const_vec4_operand_is_not_misread_as_opcode() {
        let (outcome, patterns) = decode(&[0x42, 0x00, 0x00]);
        let DecodeOutcome::UnsupportedOpcode {
            opcode,
            offset,
            previous,
            ..
        } = outcome
        else {
            panic!("expected unsupported opcode after PushConstVec4");
        };

        assert_eq!(opcode, 0x00);
        assert_eq!(offset, 2);
        let previous = previous.expect("the preceding instruction should be recorded");
        assert_eq!(previous.offset, 0);
        assert_eq!(previous.opcode, Opcode::PushConstVec4);
        assert_eq!(patterns.focus_counts.push_const_vec4, 1);
    }

    #[test]
    fn known_opcode_after_push_const_vec4_decodes() {
        let (outcome, patterns) = decode(&[0x42, 0x00, 0x0F]);

        assert!(matches!(outcome, DecodeOutcome::Decoded));
        assert_eq!(patterns.focus_counts.push_const_vec4, 1);
    }
}
