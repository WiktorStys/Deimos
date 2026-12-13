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
const MAX_STAT_ROWS: usize = 20;
const MAX_MARKER_OFFSETS_IN_LOG: usize = 32;
const REPRESENTATIVE_PREVIOUS_OPCODES: [Opcode; 3] = [
    Opcode::PushSamplerState,
    Opcode::PushObjectChannelVector,
    Opcode::PushConstVec4,
];

#[derive(Clone, Debug)]
struct InstructionSummary {
    offset: usize,
    opcode: Opcode,
    bytes: String,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ZeroByteContext {
    preceding: Vec<u8>,
    following: Vec<u8>,
}

#[derive(Debug)]
enum DecodeOutcome {
    Decoded,
    UnsupportedOpcode {
        opcode: u8,
        offset: usize,
        previous: Option<InstructionSummary>,
        previous_previous_opcode: Option<u8>,
        zero_context: Option<ZeroByteContext>,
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
    opcode_transitions: Vec<(u8, u8)>,
    zero_operand_instructions: Vec<u8>,
    first_opcode: Option<u8>,
    last_opcode: Option<u8>,
}

struct ExpressionReport {
    resource_id: String,
    tag: TagHash,
    stage: ShaderStage,
    bytecode_len: usize,
    outcome: DecodeOutcome,
    patterns: DecodePatterns,
}

#[derive(Default)]
struct RepresentativeFailureSamples {
    by_opcode: BTreeMap<u8, RepresentativeFailureSample>,
}

struct RepresentativeFailureSample {
    resource_id: String,
    tag: String,
    stage: String,
    bytecode: Vec<u8>,
    bytecode_len: usize,
    failure_offset: usize,
    previous: InstructionSummary,
    preceding_bytes: Vec<u8>,
    following_bytes: Vec<u8>,
    bytecode_prefix: Vec<u8>,
    operand_metadata: RelevantOperandMetadata,
}

struct RelevantOperandMetadata {
    bytes: Vec<u8>,
    constant_count: Option<usize>,
    sampler_count: Option<usize>,
    reference_index: Option<u8>,
    reference_valid: Option<bool>,
}

#[derive(Debug, PartialEq, Eq)]
struct StrictParseSummary {
    first_unsupported: Option<(usize, u8)>,
    truncated_instruction: Option<(usize, u8, usize, usize)>,
    reached_end: bool,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ZeroMarkerExperiment {
    marker_offsets: Vec<usize>,
    additional_unsupported: Vec<(usize, u8)>,
    truncated_instruction: Option<(usize, u8, usize, usize)>,
    skipped_zero_bytes: usize,
    reached_end: bool,
}

#[derive(Clone, Copy, Debug)]
enum CandidateParseOutcome {
    Decoded,
    UnsupportedOpcode { opcode: u8, offset: usize },
    TruncatedInstruction { offset: usize },
}

#[derive(Clone, Copy, Debug)]
struct CandidateParseResult {
    outcome: CandidateParseOutcome,
    overridden_instructions: usize,
    required_instruction_overridden: bool,
    zero_extra_bytes: usize,
    nonzero_extra_bytes: usize,
    missing_extra_bytes: usize,
    valid_operand_references: usize,
    invalid_operand_references: usize,
    unchecked_operand_references: usize,
}

#[derive(Clone, Copy, Debug)]
struct SizeOverrideExperiment {
    opcode: Opcode,
    operand_reference_valid: Option<bool>,
    local_boundary: CandidateParseResult,
    family_wide: CandidateParseResult,
}

#[derive(Default)]
struct CandidateTrialTotals {
    structurally_decoded: usize,
    decoded_tags: BTreeSet<u32>,
    unknown_opcodes: BTreeMap<u8, usize>,
    failure_offsets: BTreeMap<usize, usize>,
    truncated: usize,
    decoded_without_required_override: usize,
    overridden_instructions: usize,
    zero_extra_bytes: usize,
    nonzero_extra_bytes: usize,
    missing_extra_bytes: usize,
    valid_operand_references: usize,
    invalid_operand_references: usize,
    unchecked_operand_references: usize,
}

struct OpcodeBoundaryTotals {
    opcode: Opcode,
    targeted_streams: usize,
    valid_operand_references: usize,
    invalid_operand_references: usize,
    unchecked_operand_references: usize,
    local_boundary: CandidateTrialTotals,
    family_wide: CandidateTrialTotals,
}

#[derive(Default)]
struct BoundaryExperimentTotals {
    by_opcode: BTreeMap<u8, OpcodeBoundaryTotals>,
}

impl OpcodeBoundaryTotals {
    fn new(opcode: Opcode) -> Self {
        Self {
            opcode,
            targeted_streams: 0,
            valid_operand_references: 0,
            invalid_operand_references: 0,
            unchecked_operand_references: 0,
            local_boundary: CandidateTrialTotals::default(),
            family_wide: CandidateTrialTotals::default(),
        }
    }

    fn record(&mut self, experiment: SizeOverrideExperiment, tag: TagHash) {
        self.targeted_streams += 1;
        match experiment.operand_reference_valid {
            Some(true) => self.valid_operand_references += 1,
            Some(false) => self.invalid_operand_references += 1,
            None => self.unchecked_operand_references += 1,
        }
        self.local_boundary.record(experiment.local_boundary, tag);
        self.family_wide.record(experiment.family_wide, tag);
    }
}

impl CandidateTrialTotals {
    fn record(&mut self, result: CandidateParseResult, tag: TagHash) {
        self.overridden_instructions += result.overridden_instructions;
        self.zero_extra_bytes += result.zero_extra_bytes;
        self.nonzero_extra_bytes += result.nonzero_extra_bytes;
        self.missing_extra_bytes += result.missing_extra_bytes;
        self.valid_operand_references += result.valid_operand_references;
        self.invalid_operand_references += result.invalid_operand_references;
        self.unchecked_operand_references += result.unchecked_operand_references;
        match result.outcome {
            CandidateParseOutcome::Decoded if result.required_instruction_overridden => {
                self.structurally_decoded += 1;
                self.decoded_tags.insert(tag.0);
            }
            CandidateParseOutcome::Decoded => {
                self.decoded_without_required_override += 1;
            }
            CandidateParseOutcome::UnsupportedOpcode { opcode, offset } => {
                *self.unknown_opcodes.entry(opcode).or_default() += 1;
                *self.failure_offsets.entry(offset).or_default() += 1;
            }
            CandidateParseOutcome::TruncatedInstruction { offset } => {
                self.truncated += 1;
                *self.failure_offsets.entry(offset).or_default() += 1;
            }
        }
    }
}

impl BoundaryExperimentTotals {
    fn record(&mut self, experiment: SizeOverrideExperiment, tag: TagHash) {
        self.by_opcode
            .entry(experiment.opcode as u8)
            .or_insert_with(|| OpcodeBoundaryTotals::new(experiment.opcode))
            .record(experiment, tag);
    }

    fn report(&self) {
        for opcode in [
            Opcode::PushSamplerState,
            Opcode::PushObjectChannelVector,
            Opcode::PushConstVec4,
        ] {
            let Some(totals) = self.by_opcode.get(&(opcode as u8)) else {
                continue;
            };
            tracing::info!(
                opcode = ?totals.opcode,
                baseline_zero_failure_streams = totals.targeted_streams,
                valid_existing_operand_references = totals.valid_operand_references,
                invalid_existing_operand_references = totals.invalid_operand_references,
                unchecked_operand_references = totals.unchecked_operand_references,
                local_plus_one = %format_candidate_trial(
                    &totals.local_boundary,
                    totals.targeted_streams
                ),
                family_wide_plus_one = %format_candidate_trial(
                    &totals.family_wide,
                    totals.targeted_streams
                ),
                "Isolated TFX operand-size experiment"
            );
        }
    }
}

impl RepresentativeFailureSamples {
    fn capture(
        &mut self,
        resource_id: &str,
        tag: &str,
        stage: &str,
        bytecode: &[u8],
        outcome: &DecodeOutcome,
        constant_count: usize,
        sampler_count: usize,
    ) {
        let DecodeOutcome::UnsupportedOpcode {
            opcode: 0,
            offset,
            previous: Some(previous),
            ..
        } = outcome
        else {
            return;
        };

        if !REPRESENTATIVE_PREVIOUS_OPCODES.contains(&previous.opcode) || *offset >= bytecode.len()
        {
            return;
        }

        let opcode_byte = previous.opcode as u8;
        if self.by_opcode.contains_key(&opcode_byte) {
            return;
        }

        let preceding_start = offset.saturating_sub(16);
        let following_start = offset.saturating_add(1).min(bytecode.len());
        let following_end = following_start.saturating_add(16).min(bytecode.len());
        let previous_end = previous
            .offset
            .saturating_add(previous.opcode.size())
            .min(bytecode.len());
        let operand_start = previous.offset.saturating_add(1).min(previous_end);
        let operand_bytes = bytecode[operand_start..previous_end].to_vec();
        let operand_reference_valid = validate_operand_reference(
            previous.opcode,
            bytecode,
            previous.offset,
            constant_count,
            sampler_count,
        );
        let (relevant_constant_count, relevant_sampler_count) = match previous.opcode {
            Opcode::PushConstVec4 => (Some(constant_count), None),
            Opcode::PushSamplerState => (None, Some(sampler_count)),
            _ => (None, None),
        };

        let operand_metadata = RelevantOperandMetadata {
            bytes: operand_bytes,
            constant_count: relevant_constant_count,
            sampler_count: relevant_sampler_count,
            reference_index: matches!(
                previous.opcode,
                Opcode::PushConstVec4 | Opcode::PushSamplerState
            )
            .then(|| bytecode.get(previous.offset.saturating_add(1)).copied())
            .flatten(),
            reference_valid: operand_reference_valid,
        };

        self.by_opcode.insert(
            opcode_byte,
            RepresentativeFailureSample {
                resource_id: resource_id.to_string(),
                tag: tag.to_string(),
                stage: stage.to_string(),
                bytecode: bytecode.to_vec(),
                bytecode_len: bytecode.len(),
                failure_offset: *offset,
                previous: previous.clone(),
                preceding_bytes: bytecode[preceding_start..*offset].to_vec(),
                following_bytes: bytecode[following_start..following_end].to_vec(),
                bytecode_prefix: bytecode[..bytecode.len().min(32)].to_vec(),
                operand_metadata,
            },
        );
    }

    fn report(&self) {
        for opcode in REPRESENTATIVE_PREVIOUS_OPCODES {
            let Some(sample) = self.by_opcode.get(&(opcode as u8)) else {
                tracing::warn!(
                    previous_opcode = ?opcode,
                    "No real expression sample found for TFX opcode"
                );
                continue;
            };

            let strict = summarize_strict_parse(&sample.bytecode);
            let marker_experiment = parse_with_zero_marker(&sample.bytecode);
            tracing::info!(
                resource_id = %sample.resource_id,
                tag = %sample.tag,
                stage = %sample.stage,
                bytecode_len = sample.bytecode_len,
                first_unsupported_opcode = "0x00",
                failure_offset = sample.failure_offset,
                previous_instruction = %format_instruction(Some(&sample.previous)),
                bytes_before_failure = %format_bytes(&sample.preceding_bytes),
                bytes_after_failure = %format_bytes(&sample.following_bytes),
                bytecode_prefix = %format_bytes(&sample.bytecode_prefix),
                operand_bytes = %format_bytes(&sample.operand_metadata.bytes),
                constant_count = ?sample.operand_metadata.constant_count,
                sampler_count = ?sample.operand_metadata.sampler_count,
                reference_index = ?sample.operand_metadata.reference_index,
                reference_valid = ?sample.operand_metadata.reference_valid,
                strict_first_unsupported = ?strict.first_unsupported,
                strict_truncated_instruction = ?strict.truncated_instruction,
                strict_reached_end = strict.reached_end,
                zero_marker_offsets = ?marker_experiment
                    .marker_offsets
                    .iter()
                    .take(MAX_MARKER_OFFSETS_IN_LOG)
                    .collect::<Vec<_>>(),
                omitted_zero_marker_offsets = marker_experiment
                    .marker_offsets
                    .len()
                    .saturating_sub(MAX_MARKER_OFFSETS_IN_LOG),
                zero_marker_skipped_bytes = marker_experiment.skipped_zero_bytes,
                marker_additional_unsupported_opcodes = ?marker_experiment.additional_unsupported,
                marker_truncated_instruction = ?marker_experiment.truncated_instruction,
                marker_reached_end = marker_experiment.reached_end,
                "Representative real TFX expression failure"
            );
        }
    }
}

fn summarize_strict_parse(bytecode: &[u8]) -> StrictParseSummary {
    match decode(bytecode).0 {
        DecodeOutcome::Decoded => StrictParseSummary {
            first_unsupported: None,
            truncated_instruction: None,
            reached_end: true,
        },
        DecodeOutcome::UnsupportedOpcode { opcode, offset, .. } => StrictParseSummary {
            first_unsupported: Some((offset, opcode)),
            truncated_instruction: None,
            reached_end: false,
        },
        DecodeOutcome::TruncatedInstruction {
            opcode,
            offset,
            expected_size,
            available_size,
            ..
        } => StrictParseSummary {
            first_unsupported: None,
            truncated_instruction: Some((offset, opcode as u8, expected_size, available_size)),
            reached_end: false,
        },
    }
}

fn parse_with_zero_marker(bytecode: &[u8]) -> ZeroMarkerExperiment {
    let mut result = ZeroMarkerExperiment::default();
    let mut offset = 0usize;

    while offset < bytecode.len() {
        let byte = bytecode[offset];
        let Ok(opcode) = Opcode::try_from(byte) else {
            if byte == 0 {
                result.marker_offsets.push(offset);
                result.skipped_zero_bytes += 1;
                offset += 1;
            } else {
                result.additional_unsupported.push((offset, byte));
                break;
            }
            continue;
        };

        let instruction_size = opcode.size();
        let available_size = bytecode.len() - offset;
        if instruction_size > available_size {
            result.truncated_instruction = Some((offset, byte, instruction_size, available_size));
            break;
        }

        offset += instruction_size;
    }

    result.reached_end = offset == bytecode.len()
        && result.additional_unsupported.is_empty()
        && result.truncated_instruction.is_none();
    result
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
    let mut boundary_experiments = BoundaryExperimentTotals::default();
    let mut representative_samples = RepresentativeFailureSamples::default();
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

            let (report, experiment) = analyze_expression(
                format!("scope={scope_name} tag={tag}"),
                *tag,
                stage,
                bytecode,
                stage_data.core.bytecode_constants.len(),
                stage_data.core.samplers.len(),
            );
            if let Some(experiment) = experiment {
                boundary_experiments.record(experiment, *tag);
            }
            representative_samples.capture(
                &report.resource_id,
                &report.tag.to_string(),
                &format!("{:?}", report.stage),
                bytecode,
                &report.outcome,
                stage_data.core.bytecode_constants.len(),
                stage_data.core.samplers.len(),
            );
            reports.push(report);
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

            let (report, experiment) = analyze_expression(
                format!(
                    "technique={technique_name} tag={tag} shader={}",
                    stage_data.shader
                ),
                *tag,
                stage,
                bytecode,
                stage_data.core.bytecode_constants.len(),
                stage_data.core.samplers.len(),
            );
            if let Some(experiment) = experiment {
                boundary_experiments.record(experiment, *tag);
            }
            representative_samples.capture(
                &report.resource_id,
                &report.tag.to_string(),
                &format!("{:?}", report.stage),
                bytecode,
                &report.outcome,
                stage_data.core.bytecode_constants.len(),
                stage_data.core.samplers.len(),
            );
            reports.push(report);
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
        &boundary_experiments,
        &representative_samples,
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
    constant_count: usize,
    sampler_count: usize,
) -> (ExpressionReport, Option<SizeOverrideExperiment>) {
    let (outcome, patterns) = decode(bytecode);
    let experiment =
        run_size_override_experiment(bytecode, &outcome, constant_count, sampler_count);
    (
        ExpressionReport {
            resource_id,
            tag,
            stage,
            bytecode_len: bytecode.len(),
            outcome,
            patterns,
        },
        experiment,
    )
}

#[derive(Clone, Copy)]
enum BoundaryOverride {
    AtOffset(usize),
    FamilyWide,
}

fn run_size_override_experiment(
    bytecode: &[u8],
    outcome: &DecodeOutcome,
    constant_count: usize,
    sampler_count: usize,
) -> Option<SizeOverrideExperiment> {
    let DecodeOutcome::UnsupportedOpcode {
        opcode: 0,
        offset,
        previous: Some(previous),
        ..
    } = outcome
    else {
        return None;
    };

    if !matches!(
        previous.opcode,
        Opcode::PushSamplerState | Opcode::PushObjectChannelVector | Opcode::PushConstVec4
    ) || previous.offset.checked_add(previous.opcode.size()) != Some(*offset)
    {
        return None;
    }

    let operand_reference_valid = validate_operand_reference(
        previous.opcode,
        bytecode,
        previous.offset,
        constant_count,
        sampler_count,
    );

    let target_occurrence =
        count_target_occurrences_before(bytecode, previous.opcode, previous.offset)?;
    Some(SizeOverrideExperiment {
        opcode: previous.opcode,
        operand_reference_valid,
        local_boundary: parse_with_extra_operand(
            bytecode,
            previous.opcode,
            BoundaryOverride::AtOffset(previous.offset),
            target_occurrence,
            constant_count,
            sampler_count,
        ),
        family_wide: parse_with_extra_operand(
            bytecode,
            previous.opcode,
            BoundaryOverride::FamilyWide,
            target_occurrence,
            constant_count,
            sampler_count,
        ),
    })
}

fn parse_with_extra_operand(
    bytecode: &[u8],
    target: Opcode,
    boundary_override: BoundaryOverride,
    required_occurrence: usize,
    constant_count: usize,
    sampler_count: usize,
) -> CandidateParseResult {
    let mut result = CandidateParseResult {
        outcome: CandidateParseOutcome::Decoded,
        overridden_instructions: 0,
        required_instruction_overridden: false,
        zero_extra_bytes: 0,
        nonzero_extra_bytes: 0,
        missing_extra_bytes: 0,
        valid_operand_references: 0,
        invalid_operand_references: 0,
        unchecked_operand_references: 0,
    };
    let mut offset = 0usize;
    let mut target_occurrence = 0usize;

    while offset < bytecode.len() {
        let opcode_byte = bytecode[offset];
        let Ok(opcode) = Opcode::try_from(opcode_byte) else {
            result.outcome = CandidateParseOutcome::UnsupportedOpcode {
                opcode: opcode_byte,
                offset,
            };
            return result;
        };

        let base_size = opcode.size();
        let current_target_occurrence = if opcode == target {
            let occurrence = target_occurrence;
            target_occurrence += 1;
            Some(occurrence)
        } else {
            None
        };
        let override_this_instruction = opcode == target
            && match boundary_override {
                BoundaryOverride::AtOffset(target_offset) => offset == target_offset,
                BoundaryOverride::FamilyWide => true,
            };
        let instruction_size = if override_this_instruction {
            result.overridden_instructions += 1;
            if matches!(boundary_override, BoundaryOverride::AtOffset(target_offset) if offset == target_offset)
                || current_target_occurrence == Some(required_occurrence)
            {
                result.required_instruction_overridden = true;
            }
            match validate_operand_reference(
                opcode,
                bytecode,
                offset,
                constant_count,
                sampler_count,
            ) {
                Some(true) => result.valid_operand_references += 1,
                Some(false) => result.invalid_operand_references += 1,
                None => result.unchecked_operand_references += 1,
            }
            match bytecode.get(offset + base_size) {
                Some(0) => result.zero_extra_bytes += 1,
                Some(_) => result.nonzero_extra_bytes += 1,
                None => result.missing_extra_bytes += 1,
            }
            base_size + 1
        } else {
            base_size
        };

        let available_size = bytecode.len() - offset;
        if instruction_size > available_size {
            result.outcome = CandidateParseOutcome::TruncatedInstruction { offset };
            return result;
        }
        offset += instruction_size;
    }

    result
}

fn count_target_occurrences_before(
    bytecode: &[u8],
    target: Opcode,
    target_offset: usize,
) -> Option<usize> {
    let mut offset = 0usize;
    let mut occurrences = 0usize;
    while offset < target_offset {
        let opcode = Opcode::try_from(*bytecode.get(offset)?).ok()?;
        if opcode == target {
            occurrences += 1;
        }
        offset += opcode.size();
    }
    (offset == target_offset).then_some(occurrences)
}

fn validate_operand_reference(
    opcode: Opcode,
    bytecode: &[u8],
    offset: usize,
    constant_count: usize,
    sampler_count: usize,
) -> Option<bool> {
    match opcode {
        Opcode::PushSamplerState => bytecode
            .get(offset + 1)
            .map(|index| usize::from(*index) < sampler_count),
        Opcode::PushConstVec4 => bytecode
            .get(offset + 1)
            .map(|index| *index < constant_count as u8),
        Opcode::PushObjectChannelVector => None,
        _ => None,
    }
}

fn format_candidate_trial(totals: &CandidateTrialTotals, targeted_streams: usize) -> String {
    format!(
        "structurally_decoded={}/{}, contradicting_streams={}, decoded_tags={}, decoded_without_target_adjustment={}, later_unknown_opcodes={}, truncated={}, failure_offsets={}, overridden_instructions={}, extra_bytes_zero/nonzero/missing={}/{}/{}, adjusted_operand_references_valid/invalid/unchecked={}/{}/{}",
        totals.structurally_decoded,
        targeted_streams,
        targeted_streams.saturating_sub(totals.structurally_decoded),
        totals.decoded_tags.len(),
        totals.decoded_without_required_override,
        format_frequencies(
            &totals.unknown_opcodes,
            MAX_STAT_ROWS,
            |opcode| opcode_name(*opcode)
        ),
        totals.truncated,
        format_frequencies(&totals.failure_offsets, 8, |offset| offset.to_string()),
        totals.overridden_instructions,
        totals.zero_extra_bytes,
        totals.nonzero_extra_bytes,
        totals.missing_extra_bytes,
        totals.valid_operand_references,
        totals.invalid_operand_references,
        totals.unchecked_operand_references,
    )
}

fn decode(bytecode: &[u8]) -> (DecodeOutcome, DecodePatterns) {
    let mut patterns = DecodePatterns::default();
    let mut previous: Option<InstructionSummary> = None;
    let mut previous_previous_opcode: Option<u8> = None;
    let mut offset = 0usize;

    for instruction in OpcodeIterator::new(bytecode) {
        let (opcode, operands) = match instruction {
            Ok(instruction) => instruction,
            Err(_) => {
                let window_offset = offset.saturating_sub(BYTE_WINDOW_RADIUS);
                let window_end = offset
                    .saturating_add(BYTE_WINDOW_RADIUS + 1)
                    .min(bytecode.len());
                let zero_context = if bytecode[offset] == 0 {
                    let following_start = offset + 1;
                    let following_end = (following_start + 4).min(bytecode.len());
                    Some(ZeroByteContext {
                        preceding: bytecode[offset.saturating_sub(4)..offset].to_vec(),
                        following: bytecode[following_start..following_end].to_vec(),
                    })
                } else {
                    None
                };
                return (
                    DecodeOutcome::UnsupportedOpcode {
                        opcode: bytecode[offset],
                        offset,
                        previous,
                        previous_previous_opcode,
                        zero_context,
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

        let opcode_byte = opcode as u8;
        patterns.first_opcode.get_or_insert(opcode_byte);
        if operands.contains(&0) {
            patterns.zero_operand_instructions.push(opcode_byte);
        }
        if let Some(previous_instruction) = &previous {
            patterns
                .opcode_transitions
                .push((previous_instruction.opcode as u8, opcode_byte));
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
        previous_previous_opcode = previous
            .as_ref()
            .map(|instruction| instruction.opcode as u8);
        previous = Some(InstructionSummary {
            offset,
            opcode,
            bytes: format_bytes(&bytecode[offset..next_offset]),
        });
        patterns.last_opcode = Some(opcode_byte);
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
    boundary_experiments: &BoundaryExperimentTotals,
    representative_samples: &RepresentativeFailureSamples,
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

    report_zero_opcode_analysis(reports);
    boundary_experiments.report();
    representative_samples.report();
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

#[derive(Default)]
struct ZeroOpcodeStatistics {
    zero_failure_streams: usize,
    previous_opcodes: BTreeMap<Option<u8>, usize>,
    predecessor_pairs: BTreeMap<(Option<u8>, Option<u8>), usize>,
    contexts: BTreeMap<ZeroByteContext, usize>,
    offsets: BTreeMap<usize, usize>,
    failure_lengths: BTreeMap<usize, usize>,
    offset_modulo_4: [usize; 4],
    preceded_by_zero: usize,
    followed_by_zero: usize,
    at_end_of_stream: usize,
    decoded_expressions: usize,
    decoded_lengths: BTreeMap<usize, usize>,
    decoded_first_opcodes: BTreeMap<u8, usize>,
    decoded_terminal_opcodes: BTreeMap<u8, usize>,
    decoded_transitions: BTreeMap<(u8, u8), usize>,
    decoded_zero_operand_instructions: BTreeMap<u8, usize>,
}

fn report_zero_opcode_analysis(reports: &[ExpressionReport]) {
    let mut statistics = ZeroOpcodeStatistics::default();
    for report in reports {
        match &report.outcome {
            DecodeOutcome::Decoded => {
                statistics.decoded_expressions += 1;
                *statistics
                    .decoded_lengths
                    .entry(report.bytecode_len)
                    .or_default() += 1;
                if let Some(opcode) = report.patterns.first_opcode {
                    *statistics.decoded_first_opcodes.entry(opcode).or_default() += 1;
                }
                if let Some(opcode) = report.patterns.last_opcode {
                    *statistics
                        .decoded_terminal_opcodes
                        .entry(opcode)
                        .or_default() += 1;
                }
                for (previous, opcode) in &report.patterns.opcode_transitions {
                    *statistics
                        .decoded_transitions
                        .entry((*previous, *opcode))
                        .or_default() += 1;
                }
                for opcode in &report.patterns.zero_operand_instructions {
                    *statistics
                        .decoded_zero_operand_instructions
                        .entry(*opcode)
                        .or_default() += 1;
                }
            }
            DecodeOutcome::UnsupportedOpcode {
                opcode: 0,
                offset,
                previous,
                previous_previous_opcode,
                zero_context,
                ..
            } => {
                statistics.zero_failure_streams += 1;
                let previous_opcode = previous
                    .as_ref()
                    .map(|instruction| instruction.opcode as u8);
                *statistics
                    .previous_opcodes
                    .entry(previous_opcode)
                    .or_default() += 1;
                *statistics
                    .predecessor_pairs
                    .entry((*previous_previous_opcode, previous_opcode))
                    .or_default() += 1;
                *statistics.offsets.entry(*offset).or_default() += 1;
                statistics.offset_modulo_4[*offset % 4] += 1;
                *statistics
                    .failure_lengths
                    .entry(report.bytecode_len)
                    .or_default() += 1;

                if let Some(context) = zero_context {
                    if context.preceding.last() == Some(&0) {
                        statistics.preceded_by_zero += 1;
                    }
                    if context.following.first() == Some(&0) {
                        statistics.followed_by_zero += 1;
                    }
                    if context.following.is_empty() {
                        statistics.at_end_of_stream += 1;
                    }
                    *statistics.contexts.entry(context.clone()).or_default() += 1;
                }
            }
            _ => {}
        }
    }

    let push_const_vec4_failures = statistics
        .previous_opcodes
        .get(&Some(Opcode::PushConstVec4 as u8))
        .copied()
        .unwrap_or_default();
    let non_push_const_vec4_failures = statistics.zero_failure_streams - push_const_vec4_failures;
    tracing::info!(
        zero_failure_streams = statistics.zero_failure_streams,
        previous_opcode_distribution = %format_frequencies(
            &statistics.previous_opcodes,
            256,
            |opcode| opcode.map(opcode_name).unwrap_or_else(|| "<stream-start>".to_string())
        ),
        predecessor_opcode_pairs = %format_predecessor_pairs(
            &statistics.predecessor_pairs,
            &statistics.decoded_first_opcodes,
            &statistics.decoded_transitions
        ),
        byte_context_patterns = %format_frequencies(
            &statistics.contexts,
            MAX_STAT_ROWS,
            format_zero_context
        ),
        failure_offsets = %format_frequencies(
            &statistics.offsets,
            MAX_STAT_ROWS,
            |offset| offset.to_string()
        ),
        failure_offset_modulo_4 = ?statistics.offset_modulo_4,
        failure_expression_lengths = %format_length_distribution(&statistics.failure_lengths),
        zero_after_push_const_vec4 = push_const_vec4_failures,
        zero_after_non_push_const_vec4 = non_push_const_vec4_failures,
        preceding_byte_was_zero = statistics.preceded_by_zero,
        following_byte_was_zero = statistics.followed_by_zero,
        zero_at_expression_end = statistics.at_end_of_stream,
        "TFX 0x00 first-unsupported context statistics"
    );
    tracing::info!(
        iterator_decoded_expressions = statistics.decoded_expressions,
        decoded_expression_lengths = %format_length_distribution(&statistics.decoded_lengths),
        decoded_first_opcodes = %format_frequencies(
            &statistics.decoded_first_opcodes,
            MAX_STAT_ROWS,
            |opcode| opcode_name(*opcode)
        ),
        decoded_terminal_opcodes = %format_frequencies(
            &statistics.decoded_terminal_opcodes,
            MAX_STAT_ROWS,
            |opcode| opcode_name(*opcode)
        ),
        decoded_opcode_transitions = %format_frequencies(
            &statistics.decoded_transitions,
            MAX_STAT_ROWS,
            |(previous, opcode)| format!("{} -> {}", opcode_name(*previous), opcode_name(*opcode))
        ),
        decoded_instructions_with_zero_operand = %format_frequencies(
            &statistics.decoded_zero_operand_instructions,
            MAX_STAT_ROWS,
            |opcode| opcode_name(*opcode)
        ),
        "Comparison with iterator-decoded expressions"
    );
}

fn format_frequencies<K, F>(counts: &BTreeMap<K, usize>, limit: usize, format_key: F) -> String
where
    K: Ord,
    F: Fn(&K) -> String,
{
    let mut entries = counts.iter().collect::<Vec<_>>();
    entries.sort_by(|(left_key, left_count), (right_key, right_count)| {
        right_count
            .cmp(left_count)
            .then_with(|| left_key.cmp(right_key))
    });

    let omitted = entries.len().saturating_sub(limit);
    entries
        .into_iter()
        .take(limit)
        .map(|(key, count)| format!("{}: {count}", format_key(key)))
        .chain((omitted > 0).then(|| format!("... {omitted} more")))
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_predecessor_pairs(
    failing_pairs: &BTreeMap<(Option<u8>, Option<u8>), usize>,
    decoded_first_opcodes: &BTreeMap<u8, usize>,
    decoded_transitions: &BTreeMap<(u8, u8), usize>,
) -> String {
    let mut entries = failing_pairs.iter().collect::<Vec<_>>();
    entries.sort_by(|(left_pair, left_count), (right_pair, right_count)| {
        right_count
            .cmp(left_count)
            .then_with(|| left_pair.cmp(right_pair))
    });

    let omitted = entries.len().saturating_sub(MAX_STAT_ROWS);
    entries
        .into_iter()
        .take(MAX_STAT_ROWS)
        .map(|((before_previous, previous), failure_count)| {
            let pair_name = match (before_previous, previous) {
                (Some(before_previous), Some(previous)) => format!(
                    "{} -> {}",
                    opcode_name(*before_previous),
                    opcode_name(*previous)
                ),
                (None, Some(previous)) => {
                    format!("<stream-start> -> {}", opcode_name(*previous))
                }
                (Some(before_previous), None) => {
                    format!("{} -> <none>", opcode_name(*before_previous))
                }
                (None, None) => "<stream-start>".to_string(),
            };
            let decoded_count = match (before_previous, previous) {
                (None, Some(previous)) => decoded_first_opcodes.get(previous),
                (Some(before_previous), Some(previous)) => {
                    decoded_transitions.get(&(*before_previous, *previous))
                }
                _ => None,
            }
            .copied()
            .unwrap_or_default();
            format!("{pair_name} [zero={failure_count}, decoded={decoded_count}]")
        })
        .chain((omitted > 0).then(|| format!("... {omitted} more")))
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_zero_context(context: &ZeroByteContext) -> String {
    let preceding = if context.preceding.is_empty() {
        "<start>".to_string()
    } else {
        format_bytes(&context.preceding)
    };
    let following = if context.following.is_empty() {
        "<end>".to_string()
    } else {
        format_bytes(&context.following)
    };
    format!("{preceding} [00] {following}")
}

fn format_length_distribution(lengths: &BTreeMap<usize, usize>) -> String {
    let range = match (lengths.first_key_value(), lengths.last_key_value()) {
        (Some((minimum, _)), Some((maximum, _))) => format!(
            "min={minimum}, p50={}, p90={}, max={maximum}",
            percentile(lengths, 50, 100).unwrap_or_default(),
            percentile(lengths, 90, 100).unwrap_or_default()
        ),
        _ => "no expressions".to_string(),
    };
    format!(
        "{range}; common={}",
        format_frequencies(lengths, MAX_STAT_ROWS, |length| length.to_string())
    )
}

fn percentile(
    counts: &BTreeMap<usize, usize>,
    numerator: usize,
    denominator: usize,
) -> Option<usize> {
    let total = counts.values().sum::<usize>();
    let target_index = total.checked_sub(1)? * numerator / denominator;
    let mut cumulative = 0usize;
    for (value, count) in counts {
        cumulative += count;
        if cumulative > target_index {
            return Some(*value);
        }
    }
    None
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
            previous_previous_opcode,
            zero_context,
            window_offset,
            window,
        } => {
            let preceding_four_bytes = zero_context
                .as_ref()
                .map(|context| format_bytes(&context.preceding))
                .unwrap_or_default();
            let following_four_bytes = zero_context
                .as_ref()
                .map(|context| format_bytes(&context.following))
                .unwrap_or_default();
            tracing::info!(
                resource_id = %report.resource_id,
                tag = %report.tag,
                stage = ?report.stage,
                bytecode_len = report.bytecode_len,
                first_unsupported_opcode = %format!("0x{opcode:02X}"),
                byte_offset = offset,
                previous_instruction = %format_instruction(previous.as_ref()),
                previous_previous_opcode = %previous_previous_opcode
                    .map(opcode_name)
                    .unwrap_or_else(|| "none".to_string()),
                preceding_four_bytes = %preceding_four_bytes,
                following_four_bytes = %following_four_bytes,
                byte_window_offset = window_offset,
                byte_window = %window,
                focus_counts = %focus_counts,
                focus_transitions = %focus_transitions,
                status = "unsupported_opcode",
                "TFX expression"
            )
        }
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
    use super::{
        CandidateParseOutcome, DecodeOutcome, RepresentativeFailureSamples, StrictParseSummary,
        ZeroMarkerExperiment, decode, parse_with_zero_marker, run_size_override_experiment,
        summarize_strict_parse,
    };
    use deimos_render::tfx::expression_vm::opcodes::Opcode;

    #[test]
    fn push_const_vec4_operand_is_not_misread_as_opcode() {
        let (outcome, patterns) = decode(&[0x0C, 0x42, 0x00, 0x00, 0x03, 0x42]);
        let DecodeOutcome::UnsupportedOpcode {
            opcode,
            offset,
            previous,
            previous_previous_opcode,
            zero_context,
            ..
        } = outcome
        else {
            panic!("expected unsupported opcode after PushConstVec4");
        };

        assert_eq!(opcode, 0x00);
        assert_eq!(offset, 3);
        let previous = previous.expect("the preceding instruction should be recorded");
        assert_eq!(previous.offset, 1);
        assert_eq!(previous.opcode, Opcode::PushConstVec4);
        assert_eq!(previous_previous_opcode, Some(Opcode::Merge1_3 as u8));
        let zero_context = zero_context.expect("the zero-byte context should be recorded");
        assert_eq!(zero_context.preceding, [0x0C, 0x42, 0x00]);
        assert_eq!(zero_context.following, [0x03, 0x42]);
        assert_eq!(patterns.focus_counts.push_const_vec4, 1);
    }

    #[test]
    fn known_opcode_after_push_const_vec4_decodes() {
        let (outcome, patterns) = decode(&[0x42, 0x00, 0x0F]);

        assert!(matches!(outcome, DecodeOutcome::Decoded));
        assert_eq!(patterns.focus_counts.push_const_vec4, 1);
        assert_eq!(
            patterns.zero_operand_instructions,
            [Opcode::PushConstVec4 as u8]
        );
    }

    #[test]
    fn isolated_extra_operand_candidates_recover_three_family_fixtures() {
        let fixtures = [
            (
                &[0x61, 0x00, 0x00, 0x5A, 0x01][..],
                0,
                1,
                Opcode::PushSamplerState,
                Some(true),
            ),
            (
                &[0x62, 0x01, 0x02, 0x03, 0x04, 0x00, 0x0F][..],
                0,
                0,
                Opcode::PushObjectChannelVector,
                None,
            ),
            (
                &[0x42, 0x00, 0x00, 0x0F][..],
                1,
                0,
                Opcode::PushConstVec4,
                Some(true),
            ),
        ];

        for (bytecode, constants, samplers, expected_opcode, expected_reference_validity) in
            fixtures
        {
            let (outcome, _) = decode(bytecode);
            assert!(matches!(
                outcome,
                DecodeOutcome::UnsupportedOpcode { opcode: 0, .. }
            ));

            let experiment = run_size_override_experiment(bytecode, &outcome, constants, samplers)
                .expect("the failed instruction should be a selected opcode family");
            assert_eq!(experiment.opcode, expected_opcode);
            assert_eq!(
                experiment.operand_reference_valid,
                expected_reference_validity
            );
            assert!(matches!(
                experiment.local_boundary.outcome,
                CandidateParseOutcome::Decoded
            ));
            assert!(matches!(
                experiment.family_wide.outcome,
                CandidateParseOutcome::Decoded
            ));
            assert_eq!(experiment.local_boundary.zero_extra_bytes, 1);
        }
    }

    #[test]
    fn captures_only_one_sample_per_previous_opcode() {
        let fixtures = [
            (
                &[0x61, 0x00, 0x00, 0x0F][..],
                0,
                1,
                Opcode::PushSamplerState,
            ),
            (
                &[0x62, 0x01, 0x02, 0x03, 0x04, 0x00, 0x0F][..],
                0,
                0,
                Opcode::PushObjectChannelVector,
            ),
            (&[0x42, 0x00, 0x00, 0x0F][..], 1, 0, Opcode::PushConstVec4),
        ];
        let mut samples = RepresentativeFailureSamples::default();

        for (bytecode, constants, samplers, expected_opcode) in fixtures {
            let (outcome, _) = decode(bytecode);
            assert!(matches!(
                outcome,
                DecodeOutcome::UnsupportedOpcode { opcode: 0, .. }
            ));
            samples.capture(
                "scope=fixture",
                "fixture-tag",
                "Vertex",
                bytecode,
                &outcome,
                constants,
                samplers,
            );
            assert!(samples.by_opcode.contains_key(&(expected_opcode as u8)));
        }

        let later_sampler_failure = [0x61, 0x00, 0x00, 0x0F];
        let (outcome, _) = decode(&later_sampler_failure);
        samples.capture(
            "scope=later",
            "later-tag",
            "Pixel",
            &later_sampler_failure,
            &outcome,
            0,
            1,
        );

        assert_eq!(samples.by_opcode.len(), 3);
        assert_eq!(
            samples
                .by_opcode
                .get(&(Opcode::PushSamplerState as u8))
                .unwrap()
                .resource_id,
            "scope=fixture"
        );
    }

    #[test]
    fn representative_sample_windows_are_bounded_and_include_operand_metadata() {
        let mut bytecode = vec![0x0F; 40];
        bytecode.extend([0x42, 0x07, 0x00]);
        bytecode.extend([0x0F; 18]);
        let (outcome, _) = decode(&bytecode);
        let mut samples = RepresentativeFailureSamples::default();

        samples.capture(
            "scope=fixture",
            "fixture-tag",
            "Vertex",
            &bytecode,
            &outcome,
            8,
            0,
        );

        let sample = samples
            .by_opcode
            .get(&(Opcode::PushConstVec4 as u8))
            .unwrap();
        assert_eq!(sample.failure_offset, 42);
        assert_eq!(sample.preceding_bytes.len(), 16);
        assert_eq!(sample.following_bytes.len(), 16);
        assert_eq!(sample.bytecode_prefix, [0x0F; 32]);
        assert_eq!(sample.operand_metadata.bytes, [0x07]);
        assert_eq!(sample.operand_metadata.constant_count, Some(8));
        assert_eq!(sample.operand_metadata.reference_index, Some(7));
        assert_eq!(sample.operand_metadata.reference_valid, Some(true));
    }

    #[test]
    fn zero_marker_experiment_compares_strict_parse_and_continues() {
        let bytecode = [0x61, 0x00, 0x00, 0x5A, 0x01, 0x31, 0x00];

        assert_eq!(
            summarize_strict_parse(&bytecode),
            StrictParseSummary {
                first_unsupported: Some((2, 0x00)),
                truncated_instruction: None,
                reached_end: false,
            }
        );
        assert_eq!(
            parse_with_zero_marker(&bytecode),
            ZeroMarkerExperiment {
                marker_offsets: vec![2, 6],
                additional_unsupported: vec![],
                truncated_instruction: None,
                skipped_zero_bytes: 2,
                reached_end: true,
            }
        );
    }

    #[test]
    fn zero_marker_experiment_does_not_skip_zero_operands() {
        let bytecode = [0x42, 0x00, 0x0F];

        assert!(summarize_strict_parse(&bytecode).reached_end);
        assert_eq!(
            parse_with_zero_marker(&bytecode),
            ZeroMarkerExperiment {
                marker_offsets: vec![],
                additional_unsupported: vec![],
                truncated_instruction: None,
                skipped_zero_bytes: 0,
                reached_end: true,
            }
        );
    }

    #[test]
    fn zero_marker_experiment_records_unknowns_and_truncation() {
        let unknown_bytecode = [0x42, 0x00, 0x00, 0x70, 0x0F];
        assert_eq!(
            parse_with_zero_marker(&unknown_bytecode),
            ZeroMarkerExperiment {
                marker_offsets: vec![2],
                additional_unsupported: vec![(3, 0x70)],
                truncated_instruction: None,
                skipped_zero_bytes: 1,
                reached_end: false,
            }
        );

        let truncated_bytecode = [0x62, 0x00, 0x00, 0x5E, 0x01, 0x00, 0x62];
        assert_eq!(
            parse_with_zero_marker(&truncated_bytecode),
            ZeroMarkerExperiment {
                marker_offsets: vec![5],
                additional_unsupported: vec![],
                truncated_instruction: Some((6, 0x62, 5, 1)),
                skipped_zero_bytes: 1,
                reached_end: false,
            }
        );
    }
}
