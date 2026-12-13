use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, ensure};
use deimos_data::tfx::{
    ShaderStage,
    scope::SScope,
    technique::{SDynamicCore, STechnique},
};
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
const MAX_SEMANTIC_EXAMPLES: usize = 16;
const ORIGINAL_CRASH_SCOPE_TAG: u32 = 0x80A9A034;
const REPRESENTATIVE_PREVIOUS_OPCODES: [Opcode; 3] = [
    Opcode::PushSamplerState,
    Opcode::PushObjectChannelVector,
    Opcode::PushConstVec4,
];
#[cfg(feature = "tfx-zero-boundary-prototype")]
const EXPECTED_CRASH_BYTECODE: [u8; 76] = [
    0x4C, 0x02, 0x1A, 0x55, 0x00, 0x4C, 0x02, 0x0E, 0x55, 0x04, 0x4C, 0x02, 0x12, 0x55, 0x08, 0x4A,
    0x02, 0x00, 0x4A, 0x02, 0x01, 0x0C, 0x42, 0x00, 0x00, 0x4A, 0x02, 0x00, 0x4A, 0x02, 0x01, 0x0C,
    0x04, 0x0D, 0x53, 0x0C, 0x4B, 0x02, 0x01, 0x53, 0x0D, 0x4B, 0x02, 0x02, 0x53, 0x0E, 0x4B, 0x02,
    0x03, 0x53, 0x0F, 0x4C, 0x02, 0x0A, 0x55, 0x10, 0x4B, 0x02, 0x04, 0x53, 0x14, 0x4B, 0x02, 0x05,
    0x53, 0x15, 0x4B, 0x02, 0x46, 0x53, 0x16, 0x4C, 0x02, 0x3E, 0x55, 0x17,
];

#[derive(Clone, Debug, PartialEq, Eq)]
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
    expression: SemanticExpression,
    failure_offset: usize,
    previous: InstructionSummary,
    preceding_bytes: Vec<u8>,
    following_bytes: Vec<u8>,
    bytecode_prefix: Vec<u8>,
    operand_metadata: RelevantOperandMetadata,
}

#[derive(Clone)]
struct SemanticExpression {
    resource_id: String,
    tag: String,
    stage: String,
    bytecode: Vec<u8>,
    constant_count: usize,
    sampler_count: usize,
    output_count: Option<usize>,
    output_metadata_error: Option<String>,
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

#[derive(Debug, PartialEq, Eq)]
struct DecodedInstruction {
    offset: usize,
    opcode: Opcode,
    operands: Vec<u8>,
}

#[derive(Debug, PartialEq, Eq)]
struct MarkerDecodedStream {
    experiment: ZeroMarkerExperiment,
    instructions: Vec<DecodedInstruction>,
}

#[derive(Debug)]
struct ReferenceCheck {
    offset: usize,
    opcode: Opcode,
    kind: &'static str,
    index: usize,
    span: usize,
    bound: Option<usize>,
    valid: Option<bool>,
}

#[derive(Default)]
struct ReferenceTotals {
    total: usize,
    valid: usize,
    invalid: usize,
    unchecked: usize,
    examples: Vec<ReferenceCheck>,
}

impl ReferenceTotals {
    fn record(&mut self, check: ReferenceCheck) {
        self.total += 1;
        match check.valid {
            Some(true) => self.valid += 1,
            Some(false) => self.invalid += 1,
            None => self.unchecked += 1,
        }
        if self.examples.len() < MAX_SEMANTIC_EXAMPLES {
            self.examples.push(check);
        }
    }
}

#[derive(Debug)]
struct StackIssue {
    offset: usize,
    opcode: Opcode,
    depth: usize,
    required: usize,
}

#[derive(Default)]
struct SemanticDiagnostics {
    constant_references: ReferenceTotals,
    sampler_references: ReferenceTotals,
    output_references: ReferenceTotals,
    temp_references: ReferenceTotals,
    stack_underflows: Vec<StackIssue>,
    stack_underflow_count: usize,
    stack_overflows: Vec<StackIssue>,
    stack_overflow_count: usize,
    empty_stack_pops: Vec<(usize, Opcode)>,
    empty_stack_pop_count: usize,
    unsupported_interpreter_ops: Vec<(usize, Opcode)>,
    unsupported_interpreter_count: usize,
    stack_tracking_complete: bool,
    stack_peak: usize,
    stack_final_depth: Option<usize>,
    instructions_after_return: usize,
    operand_length_error: Option<(usize, u8, usize, usize)>,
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
    fn should_capture(&self, outcome: &DecodeOutcome) -> bool {
        let DecodeOutcome::UnsupportedOpcode {
            opcode: 0,
            previous: Some(previous),
            ..
        } = outcome
        else {
            return false;
        };

        REPRESENTATIVE_PREVIOUS_OPCODES.contains(&previous.opcode)
            && !self.by_opcode.contains_key(&(previous.opcode as u8))
    }

    fn capture(&mut self, expression: SemanticExpression, outcome: &DecodeOutcome) {
        let DecodeOutcome::UnsupportedOpcode {
            opcode: 0,
            offset,
            previous: Some(previous),
            ..
        } = outcome
        else {
            return;
        };

        if !REPRESENTATIVE_PREVIOUS_OPCODES.contains(&previous.opcode)
            || *offset >= expression.bytecode.len()
        {
            return;
        }

        let opcode_byte = previous.opcode as u8;
        if self.by_opcode.contains_key(&opcode_byte) {
            return;
        }

        let preceding_start = offset.saturating_sub(16);
        let following_start = offset.saturating_add(1).min(expression.bytecode.len());
        let following_end = following_start
            .saturating_add(16)
            .min(expression.bytecode.len());
        let previous_end = previous
            .offset
            .saturating_add(previous.opcode.size())
            .min(expression.bytecode.len());
        let operand_start = previous.offset.saturating_add(1).min(previous_end);
        let operand_bytes = expression.bytecode[operand_start..previous_end].to_vec();
        let operand_reference_valid = validate_operand_reference(
            previous.opcode,
            &expression.bytecode,
            previous.offset,
            expression.constant_count,
            expression.sampler_count,
        );
        let (relevant_constant_count, relevant_sampler_count) = match previous.opcode {
            Opcode::PushConstVec4 => (Some(expression.constant_count), None),
            Opcode::PushSamplerState => (None, Some(expression.sampler_count)),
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
            .then(|| {
                expression
                    .bytecode
                    .get(previous.offset.saturating_add(1))
                    .copied()
            })
            .flatten(),
            reference_valid: operand_reference_valid,
        };
        let preceding_bytes = expression.bytecode[preceding_start..*offset].to_vec();
        let following_bytes = expression.bytecode[following_start..following_end].to_vec();
        let bytecode_prefix = expression.bytecode[..expression.bytecode.len().min(32)].to_vec();

        self.by_opcode.insert(
            opcode_byte,
            RepresentativeFailureSample {
                expression,
                failure_offset: *offset,
                previous: previous.clone(),
                preceding_bytes,
                following_bytes,
                bytecode_prefix,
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

            let strict = summarize_strict_parse(&sample.expression.bytecode);
            let marker_experiment = parse_with_zero_marker(&sample.expression.bytecode);
            let semantic = validate_semantics(
                &sample.expression,
                &marker_experiment.instructions,
                &marker_experiment.experiment,
            );
            tracing::info!(
                resource_id = %sample.expression.resource_id,
                tag = %sample.expression.tag,
                stage = %sample.expression.stage,
                bytecode_len = sample.expression.bytecode.len(),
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
                zero_marker_offsets = ?marker_experiment.experiment
                    .marker_offsets
                    .iter()
                    .take(MAX_MARKER_OFFSETS_IN_LOG)
                    .collect::<Vec<_>>(),
                omitted_zero_marker_offsets = marker_experiment.experiment
                    .marker_offsets
                    .len()
                    .saturating_sub(MAX_MARKER_OFFSETS_IN_LOG),
                zero_marker_skipped_bytes = marker_experiment.experiment.skipped_zero_bytes,
                marker_additional_unsupported_opcodes = ?marker_experiment
                    .experiment
                    .additional_unsupported,
                marker_truncated_instruction = ?marker_experiment
                    .experiment
                    .truncated_instruction,
                marker_reached_end = marker_experiment.experiment.reached_end,
                "Representative real TFX expression failure"
            );
            report_semantic_validation(
                "representative",
                &sample.expression,
                &strict,
                &marker_experiment,
                &semantic,
            );
        }
    }
}

fn failure_follows_opcode(outcome: &DecodeOutcome, opcode: Opcode) -> bool {
    matches!(
        outcome,
        DecodeOutcome::UnsupportedOpcode {
            opcode: 0,
            previous: Some(previous),
            ..
        } if previous.opcode == opcode
    )
}

#[cfg(feature = "tfx-zero-boundary-prototype")]
#[derive(Debug, PartialEq, Eq)]
enum ZeroBoundaryPrototypeOutcome {
    NotApplicable,
    Rejected(&'static str),
    Applied {
        transformed_bytecode: Vec<u8>,
        decoded_instruction_count: usize,
    },
}

#[cfg(feature = "tfx-zero-boundary-prototype")]
fn try_exact_crash_zero_boundary_prototype(
    tag: u32,
    stage: ShaderStage,
    bytecode: &[u8],
) -> ZeroBoundaryPrototypeOutcome {
    if tag != ORIGINAL_CRASH_SCOPE_TAG || stage != ShaderStage::Vertex {
        return ZeroBoundaryPrototypeOutcome::NotApplicable;
    }
    if bytecode.len() != EXPECTED_CRASH_BYTECODE.len() {
        return ZeroBoundaryPrototypeOutcome::Rejected("unexpected bytecode length");
    }
    if bytecode != EXPECTED_CRASH_BYTECODE {
        return ZeroBoundaryPrototypeOutcome::Rejected("bytecode signature mismatch");
    }
    if !matches!(
        decode(bytecode).0,
        DecodeOutcome::UnsupportedOpcode {
            opcode: 0,
            offset: 24,
            ..
        }
    ) {
        return ZeroBoundaryPrototypeOutcome::Rejected("strict failure did not match offset 24");
    }

    let mut transformed_bytecode = Vec::with_capacity(bytecode.len() - 1);
    transformed_bytecode.extend_from_slice(&bytecode[..24]);
    transformed_bytecode.extend_from_slice(&bytecode[25..]);

    match decode(&transformed_bytecode) {
        (DecodeOutcome::Decoded, patterns) => ZeroBoundaryPrototypeOutcome::Applied {
            transformed_bytecode,
            decoded_instruction_count: patterns.opcode_transitions.len()
                + usize::from(patterns.first_opcode.is_some()),
        },
        _ => ZeroBoundaryPrototypeOutcome::Rejected(
            "transformed copy did not structurally decode to the end",
        ),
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

fn parse_with_zero_marker(bytecode: &[u8]) -> MarkerDecodedStream {
    let mut experiment = ZeroMarkerExperiment::default();
    let mut instructions = Vec::new();
    let mut offset = 0usize;

    while offset < bytecode.len() {
        let byte = bytecode[offset];
        let Ok(opcode) = Opcode::try_from(byte) else {
            if byte == 0 {
                experiment.marker_offsets.push(offset);
                experiment.skipped_zero_bytes += 1;
                offset += 1;
            } else {
                experiment.additional_unsupported.push((offset, byte));
                break;
            }
            continue;
        };

        let instruction_size = opcode.size();
        let available_size = bytecode.len() - offset;
        if instruction_size > available_size {
            experiment.truncated_instruction =
                Some((offset, byte, instruction_size, available_size));
            break;
        }

        instructions.push(DecodedInstruction {
            offset,
            opcode,
            operands: bytecode[offset + 1..offset + instruction_size].to_vec(),
        });
        offset += instruction_size;
    }

    experiment.reached_end = offset == bytecode.len()
        && experiment.additional_unsupported.is_empty()
        && experiment.truncated_instruction.is_none();
    MarkerDecodedStream {
        experiment,
        instructions,
    }
}

fn make_semantic_expression(
    resource_id: String,
    tag: String,
    stage: String,
    core: &SDynamicCore,
) -> SemanticExpression {
    let (output_count, output_metadata_error) = match read_output_count(core) {
        Ok(count) => (Some(count), None),
        Err(error) => {
            let error = format!("{error:#}");
            tracing::warn!(
                resource_id = %resource_id,
                tag = %tag,
                stage = %stage,
                error = %error,
                "Could not resolve TFX output-buffer length"
            );
            (None, Some(error))
        }
    };

    SemanticExpression {
        resource_id,
        tag,
        stage,
        bytecode: core.bytecode.clone(),
        constant_count: core.bytecode_constants.len(),
        sampler_count: core.samplers.len(),
        output_count,
        output_metadata_error,
    }
}

fn read_output_count(core: &SDynamicCore) -> anyhow::Result<usize> {
    if core.constant_buffer.is_some() {
        let manager = package_manager();
        let entry = manager
            .get_entry(core.constant_buffer)
            .context("getting constant-buffer tag entry")?;
        let data = manager
            .read_tag(entry.reference)
            .context("reading constant-buffer tag")?;
        ensure!(
            data.len() % 16 == 0,
            "constant-buffer byte length {} is not a multiple of 16",
            data.len()
        );
        Ok(data.len() / 16)
    } else {
        Ok(core.unk30.len())
    }
}

fn validate_semantics(
    expression: &SemanticExpression,
    instructions: &[DecodedInstruction],
    parse_result: &ZeroMarkerExperiment,
) -> SemanticDiagnostics {
    let mut result = SemanticDiagnostics {
        stack_tracking_complete: true,
        operand_length_error: parse_result.truncated_instruction,
        ..SemanticDiagnostics::default()
    };
    let mut stack_depth = 0usize;
    let mut stack_tracking_active = true;
    let mut returned = false;

    for (instruction_index, instruction) in instructions.iter().enumerate() {
        record_operand_references(expression, instruction, &mut result);

        match interpreter_support(instruction.opcode) {
            InterpreterSupport::Supported => {}
            InterpreterSupport::ExplicitlyUnsupported | InterpreterSupport::Unimplemented => {
                result.unsupported_interpreter_count += 1;
                if result.unsupported_interpreter_ops.len() < MAX_SEMANTIC_EXAMPLES {
                    result
                        .unsupported_interpreter_ops
                        .push((instruction.offset, instruction.opcode));
                }
                if matches!(
                    interpreter_support(instruction.opcode),
                    InterpreterSupport::Unimplemented
                ) || matches!(stack_behavior(instruction.opcode), StackBehavior::Unknown)
                {
                    stack_tracking_active = false;
                    result.stack_tracking_complete = false;
                }
            }
        }

        if instruction.opcode == Opcode::ExtReturn {
            result.instructions_after_return =
                instructions.len().saturating_sub(instruction_index + 1);
            returned = true;
            break;
        }

        if !stack_tracking_active {
            continue;
        }

        match stack_behavior(instruction.opcode) {
            StackBehavior::NoChange => {}
            StackBehavior::Push(count) => {
                const EFFECTIVE_STACK_CAPACITY: usize = 31;
                if stack_depth.saturating_add(count) > EFFECTIVE_STACK_CAPACITY {
                    result.stack_overflow_count += 1;
                    if result.stack_overflows.len() < MAX_SEMANTIC_EXAMPLES {
                        result.stack_overflows.push(StackIssue {
                            offset: instruction.offset,
                            opcode: instruction.opcode,
                            depth: stack_depth,
                            required: count,
                        });
                    }
                    stack_tracking_active = false;
                    result.stack_tracking_complete = false;
                } else {
                    stack_depth += count;
                    result.stack_peak = result.stack_peak.max(stack_depth);
                }
            }
            StackBehavior::Consume { required, consumed } => {
                if stack_depth < required {
                    result.stack_underflow_count += 1;
                    if result.stack_underflows.len() < MAX_SEMANTIC_EXAMPLES {
                        result.stack_underflows.push(StackIssue {
                            offset: instruction.offset,
                            opcode: instruction.opcode,
                            depth: stack_depth,
                            required,
                        });
                    }
                    stack_tracking_active = false;
                    result.stack_tracking_complete = false;
                } else {
                    stack_depth -= consumed;
                }
            }
            StackBehavior::SaturatingPop => {
                if stack_depth == 0 {
                    result.empty_stack_pop_count += 1;
                    if result.empty_stack_pops.len() < MAX_SEMANTIC_EXAMPLES {
                        result
                            .empty_stack_pops
                            .push((instruction.offset, instruction.opcode));
                    }
                } else {
                    stack_depth -= 1;
                }
            }
            StackBehavior::Unknown => {
                stack_tracking_active = false;
                result.stack_tracking_complete = false;
            }
        }
    }

    if stack_tracking_active && !returned {
        result.stack_final_depth = Some(stack_depth);
    }
    result
}

fn record_operand_references(
    expression: &SemanticExpression,
    instruction: &DecodedInstruction,
    result: &mut SemanticDiagnostics,
) {
    let index = instruction.operands.first().copied().map(usize::from);
    let record = |totals: &mut ReferenceTotals, kind, span, bound, index: Option<usize>| {
        let valid = index.zip(bound).map(|(index, bound)| {
            index
                .checked_add(span)
                .map(|end| end <= bound)
                .unwrap_or(false)
        });
        totals.record(ReferenceCheck {
            offset: instruction.offset,
            opcode: instruction.opcode,
            kind,
            index: index.unwrap_or_default(),
            span,
            bound,
            valid,
        });
    };

    match instruction.opcode {
        Opcode::PushConstVec4 => record(
            &mut result.constant_references,
            "constant",
            1,
            Some(expression.constant_count),
            index,
        ),
        Opcode::LerpConstant => record(
            &mut result.constant_references,
            "constant",
            2,
            Some(expression.constant_count),
            index,
        ),
        Opcode::Spline4Const => record(
            &mut result.constant_references,
            "constant",
            5,
            Some(expression.constant_count),
            index,
        ),
        Opcode::Spline8Const | Opcode::Spline8ChainConst => record(
            &mut result.constant_references,
            "constant",
            10,
            Some(expression.constant_count),
            index,
        ),
        Opcode::Gradient4Const => record(
            &mut result.constant_references,
            "constant",
            6,
            Some(expression.constant_count),
            index,
        ),
        Opcode::Unknown0x49 => record(
            &mut result.constant_references,
            "constant",
            11,
            Some(expression.constant_count),
            index,
        ),
        Opcode::PushSamplerState => record(
            &mut result.sampler_references,
            "sampler",
            1,
            Some(expression.sampler_count),
            index,
        ),
        Opcode::PushFromOutput | Opcode::PopOutput => record(
            &mut result.output_references,
            "output",
            1,
            expression.output_count,
            index,
        ),
        Opcode::PopOutputMat4 => record(
            &mut result.output_references,
            "output",
            4,
            expression.output_count,
            index,
        ),
        Opcode::PushTemp | Opcode::PopTemp => {
            record(&mut result.temp_references, "temporary", 1, Some(16), index)
        }
        _ => {}
    }
}

#[derive(Clone, Copy)]
enum InterpreterSupport {
    Supported,
    ExplicitlyUnsupported,
    Unimplemented,
}

fn interpreter_support(opcode: Opcode) -> InterpreterSupport {
    match opcode {
        Opcode::PushSamplerState
        | Opcode::PopTextureView
        | Opcode::PopSamplerState
        | Opcode::PopUav => InterpreterSupport::ExplicitlyUnsupported,

        Opcode::ExtReturn
        | Opcode::Add
        | Opcode::Add_
        | Opcode::Subtract
        | Opcode::Multiply
        | Opcode::Multiply_
        | Opcode::Divide
        | Opcode::IsZero
        | Opcode::Min
        | Opcode::Max
        | Opcode::LessThan
        | Opcode::Dot
        | Opcode::Merge1_3
        | Opcode::Merge2_2
        | Opcode::Merge3_1
        | Opcode::Cubic
        | Opcode::Lerp
        | Opcode::LerpSaturated
        | Opcode::MultiplyAdd
        | Opcode::Clamp
        | Opcode::Abs
        | Opcode::Signum
        | Opcode::Floor
        | Opcode::Ceil
        | Opcode::Round
        | Opcode::Frac
        | Opcode::Unknown0x1F
        | Opcode::Negate
        | Opcode::VectorRotationsSin
        | Opcode::VectorRotationsCos
        | Opcode::VectorRotationsSinCos
        | Opcode::Splat
        | Opcode::Permute
        | Opcode::Saturate
        | Opcode::Unknown0x25
        | Opcode::Triangle
        | Opcode::Jitter
        | Opcode::Wander
        | Opcode::Rand
        | Opcode::RandSmooth
        | Opcode::TransformVec4
        | Opcode::PushConstVec4
        | Opcode::LerpConstant
        | Opcode::Spline4Const
        | Opcode::Spline8Const
        | Opcode::Spline8ChainConst
        | Opcode::Gradient4Const
        | Opcode::Unknown0x49
        | Opcode::PushTemp
        | Opcode::PopTemp
        | Opcode::PushExternInputFloat
        | Opcode::PushExternInputVec4
        | Opcode::PushExternInputMat4
        | Opcode::PushExternInputTextureView
        | Opcode::PushExternInputUav
        | Opcode::PushFromOutput
        | Opcode::PopOutput
        | Opcode::PopOutputMat4
        | Opcode::Unknown0x5e
        | Opcode::PushGlobalChannelVector
        | Opcode::PushObjectChannelVector
        | Opcode::PushTexDimensions
        | Opcode::PushTexTilingParams
        | Opcode::PushTexTileLayerCount
        | Opcode::Unknown0x3D => InterpreterSupport::Supported,

        _ => InterpreterSupport::Unimplemented,
    }
}

enum StackBehavior {
    NoChange,
    Push(usize),
    Consume { required: usize, consumed: usize },
    SaturatingPop,
    Unknown,
}

fn stack_behavior(opcode: Opcode) -> StackBehavior {
    match opcode {
        Opcode::PushConstVec4
        | Opcode::PushTemp
        | Opcode::PushExternInputFloat
        | Opcode::PushExternInputVec4
        | Opcode::PushExternInputTextureView
        | Opcode::PushExternInputUav
        | Opcode::PushFromOutput
        | Opcode::PushGlobalChannelVector
        | Opcode::Unknown0x5e
        | Opcode::PushObjectChannelVector
        | Opcode::PushTexDimensions
        | Opcode::PushTexTilingParams
        | Opcode::PushTexTileLayerCount => StackBehavior::Push(1),
        Opcode::PushSamplerState => StackBehavior::Push(1),
        Opcode::PushExternInputMat4 => StackBehavior::Push(4),
        Opcode::PopOutput
        | Opcode::PopTemp
        | Opcode::PopTextureView
        | Opcode::PopSamplerState
        | Opcode::PopUav => StackBehavior::SaturatingPop,
        Opcode::PopOutputMat4 | Opcode::TransformVec4 => StackBehavior::Consume {
            required: 4,
            consumed: 4,
        },
        Opcode::Lerp | Opcode::LerpSaturated | Opcode::MultiplyAdd | Opcode::Clamp => {
            StackBehavior::Consume {
                required: 2,
                consumed: 2,
            }
        }
        Opcode::Add
        | Opcode::Add_
        | Opcode::Subtract
        | Opcode::Multiply
        | Opcode::Multiply_
        | Opcode::Divide
        | Opcode::Min
        | Opcode::Max
        | Opcode::LessThan
        | Opcode::Dot
        | Opcode::Merge1_3
        | Opcode::Merge2_2
        | Opcode::Merge3_1
        | Opcode::Cubic
        | Opcode::Spline8ChainConst
        | Opcode::Unknown0x3D => StackBehavior::Consume {
            required: 1,
            consumed: 1,
        },
        _ if matches!(interpreter_support(opcode), InterpreterSupport::Supported) => {
            StackBehavior::NoChange
        }
        _ => StackBehavior::Unknown,
    }
}

fn report_original_crash_expression(expression: &SemanticExpression) {
    let strict = summarize_strict_parse(&expression.bytecode);
    let marker = parse_with_zero_marker(&expression.bytecode);
    let semantics = validate_semantics(expression, &marker.instructions, &marker.experiment);
    report_semantic_validation("original_crash", expression, &strict, &marker, &semantics);
    tracing::info!(
        resource_id = %expression.resource_id,
        bytecode = %format_bytes(&expression.bytecode),
        "Original crash expression bytes"
    );
}

fn report_semantic_validation(
    role: &str,
    expression: &SemanticExpression,
    strict: &StrictParseSummary,
    marker: &MarkerDecodedStream,
    semantic: &SemanticDiagnostics,
) {
    let has_invalid_reference = [
        &semantic.constant_references,
        &semantic.sampler_references,
        &semantic.output_references,
        &semantic.temp_references,
    ]
    .iter()
    .any(|references| references.invalid > 0);
    let has_known_contradiction = has_invalid_reference
        || semantic.operand_length_error.is_some()
        || semantic.stack_underflow_count > 0
        || semantic.stack_overflow_count > 0;
    let references_complete = [
        &semantic.constant_references,
        &semantic.sampler_references,
        &semantic.output_references,
        &semantic.temp_references,
    ]
    .iter()
    .all(|references| references.unchecked == 0);
    let semantic_checks_complete = strict.reached_end
        && marker.experiment.reached_end
        && marker.experiment.skipped_zero_bytes == 0
        && marker.experiment.additional_unsupported.is_empty()
        && marker.experiment.truncated_instruction.is_none()
        && semantic.unsupported_interpreter_count == 0
        && semantic.stack_tracking_complete
        && semantic.instructions_after_return == 0
        && references_complete
        && (semantic.output_references.total == 0 || expression.output_count.is_some())
        && expression.output_metadata_error.is_none();
    let semantic_plausibility = if has_known_contradiction {
        "known_contradiction"
    } else if semantic_checks_complete {
        "plausible_under_current_model"
    } else {
        "not_established_incomplete_checks"
    };

    tracing::info!(
        role,
        resource_id = %expression.resource_id,
        tag = %expression.tag,
        stage = %expression.stage,
        bytecode_len = expression.bytecode.len(),
        constant_count = expression.constant_count,
        sampler_count = expression.sampler_count,
        output_count = ?expression.output_count,
        output_metadata_error = ?expression.output_metadata_error,
        strict_first_unsupported = ?strict.first_unsupported,
        strict_truncated_instruction = ?strict.truncated_instruction,
        strict_reached_end = strict.reached_end,
        marker_zero_offsets = ?marker
            .experiment
            .marker_offsets
            .iter()
            .take(MAX_MARKER_OFFSETS_IN_LOG)
            .collect::<Vec<_>>(),
        omitted_marker_zero_offsets = marker
            .experiment
            .marker_offsets
            .len()
            .saturating_sub(MAX_MARKER_OFFSETS_IN_LOG),
        marker_zero_bytes_skipped = marker.experiment.skipped_zero_bytes,
        marker_additional_unsupported = ?marker.experiment.additional_unsupported,
        marker_truncated_instruction = ?marker.experiment.truncated_instruction,
        marker_reached_end = marker.experiment.reached_end,
        decoded_instruction_count = marker.instructions.len(),
        constant_reference_counts = ?(
            semantic.constant_references.total,
            semantic.constant_references.valid,
            semantic.constant_references.invalid,
            semantic.constant_references.unchecked
        ),
        constant_reference_examples = %format_reference_checks(&semantic.constant_references.examples),
        sampler_reference_counts = ?(
            semantic.sampler_references.total,
            semantic.sampler_references.valid,
            semantic.sampler_references.invalid,
            semantic.sampler_references.unchecked
        ),
        sampler_reference_examples = %format_reference_checks(&semantic.sampler_references.examples),
        output_reference_counts = ?(
            semantic.output_references.total,
            semantic.output_references.valid,
            semantic.output_references.invalid,
            semantic.output_references.unchecked
        ),
        output_reference_examples = %format_reference_checks(&semantic.output_references.examples),
        temporary_reference_counts = ?(
            semantic.temp_references.total,
            semantic.temp_references.valid,
            semantic.temp_references.invalid,
            semantic.temp_references.unchecked
        ),
        temporary_reference_examples = %format_reference_checks(&semantic.temp_references.examples),
        operand_length_error = ?semantic.operand_length_error,
        stack_underflow_count = semantic.stack_underflow_count,
        stack_underflow_examples = %format_stack_issues(&semantic.stack_underflows),
        stack_overflow_count = semantic.stack_overflow_count,
        stack_overflow_examples = %format_stack_issues(&semantic.stack_overflows),
        empty_stack_pop_count = semantic.empty_stack_pop_count,
        empty_stack_pop_examples = ?semantic.empty_stack_pops,
        stack_peak_depth = semantic.stack_peak,
        stack_final_depth = ?semantic.stack_final_depth,
        stack_tracking_complete = semantic.stack_tracking_complete,
        unsupported_interpreter_count = semantic.unsupported_interpreter_count,
        unsupported_interpreter_operations = ?semantic.unsupported_interpreter_ops,
        instructions_after_return = semantic.instructions_after_return,
        known_semantic_contradiction = has_known_contradiction,
        semantic_plausibility,
        fully_validated = false,
        "TFX structural and semantic diagnostics"
    );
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
    let mut original_crash_expression = None;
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
            let is_original_crash =
                tag.0 == ORIGINAL_CRASH_SCOPE_TAG && stage == ShaderStage::Vertex;
            let is_representative = representative_samples.should_capture(&report.outcome);
            if is_original_crash || is_representative {
                let expression = make_semantic_expression(
                    report.resource_id.clone(),
                    tag.to_string(),
                    format!("{stage:?}"),
                    &stage_data.core,
                );
                if is_original_crash {
                    original_crash_expression = Some(expression.clone());
                }
                if is_representative {
                    representative_samples.capture(expression, &report.outcome);
                }
            }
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
            if representative_samples.should_capture(&report.outcome) {
                let expression = make_semantic_expression(
                    report.resource_id.clone(),
                    tag.to_string(),
                    format!("{stage:?}"),
                    &stage_data.core,
                );
                representative_samples.capture(expression, &report.outcome);
            }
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
        original_crash_expression.as_ref(),
        manager.version,
        manager.platform,
    );

    Ok(())
}

pub fn run_focused_resources() -> anyhow::Result<()> {
    let manager = package_manager();
    let mut original_found = false;
    let original_tag = TagHash(ORIGINAL_CRASH_SCOPE_TAG);
    let original_scope = manager
        .read_tag_struct::<SScope>(original_tag)
        .with_context(|| format!("reading original crash scope tag={original_tag}"))?;

    for (stage_data, stage) in original_scope.iter_stages() {
        if stage != ShaderStage::Vertex || stage_data.core.bytecode.is_empty() {
            continue;
        }

        let expression = make_semantic_expression(
            format!("scope={} tag={original_tag}", original_scope.name.0),
            original_tag.to_string(),
            format!("{stage:?}"),
            &stage_data.core,
        );
        report_original_crash_expression(&expression);
        #[cfg(feature = "tfx-zero-boundary-prototype")]
        match try_exact_crash_zero_boundary_prototype(original_tag.0, stage, &expression.bytecode) {
            ZeroBoundaryPrototypeOutcome::Applied {
                transformed_bytecode,
                decoded_instruction_count,
            } => tracing::info!(
                tag = %original_tag,
                stage = ?stage,
                original_bytecode_preserved =
                    expression.bytecode.as_slice() == EXPECTED_CRASH_BYTECODE,
                transformed_bytecode_len = transformed_bytecode.len(),
                decoded_instruction_count,
                semantic_validation = false,
                "Isolated zero-boundary prototype structurally decoded the transformed copy"
            ),
            ZeroBoundaryPrototypeOutcome::Rejected(reason) => tracing::warn!(
                tag = %original_tag,
                stage = ?stage,
                reason,
                "Isolated zero-boundary prototype rejected the expression"
            ),
            ZeroBoundaryPrototypeOutcome::NotApplicable => tracing::warn!(
                tag = %original_tag,
                stage = ?stage,
                "Isolated zero-boundary prototype unexpectedly did not match the target"
            ),
        }
        original_found = true;
        break;
    }
    ensure!(
        original_found,
        "original crash scope tag={original_tag} has no non-empty Vertex expression"
    );

    let representative_techniques = [
        (TagHash(0x80A5A02D), Opcode::PushSamplerState),
        (TagHash(0x80A00090), Opcode::PushObjectChannelVector),
    ];
    let mut samples = RepresentativeFailureSamples::default();
    for (tag, target_opcode) in representative_techniques {
        let technique = manager
            .read_tag_struct::<STechnique>(tag)
            .with_context(|| format!("reading representative technique tag={tag}"))?;
        let technique_name = manager.get_tag_name(tag).unwrap_or_else(|| tag.to_string());

        for (stage, stage_data) in technique.all_shaders() {
            let bytecode = &stage_data.core.bytecode;
            let (outcome, _) = decode(bytecode);
            if !failure_follows_opcode(&outcome, target_opcode) {
                continue;
            }

            let expression = make_semantic_expression(
                format!(
                    "technique={technique_name} tag={tag} shader={}",
                    stage_data.shader
                ),
                tag.to_string(),
                format!("{stage:?}"),
                &stage_data.core,
            );
            samples.capture(expression, &outcome);
        }
    }

    let const_scope_tag = TagHash(0x80A0202E);
    let const_scope = manager
        .read_tag_struct::<SScope>(const_scope_tag)
        .with_context(|| {
            format!("reading PushConstVec4 representative scope tag={const_scope_tag}")
        })?;
    let const_scope_name = const_scope.name.0.to_string();
    for (stage_data, stage) in const_scope.iter_stages() {
        let bytecode = &stage_data.core.bytecode;
        let (outcome, _) = decode(bytecode);
        if !failure_follows_opcode(&outcome, Opcode::PushConstVec4) {
            continue;
        }

        let expression = make_semantic_expression(
            format!("scope={const_scope_name} tag={const_scope_tag}"),
            const_scope_tag.to_string(),
            format!("{stage:?}"),
            &stage_data.core,
        );
        samples.capture(expression, &outcome);
    }

    for opcode in REPRESENTATIVE_PREVIOUS_OPCODES {
        ensure!(
            samples.by_opcode.contains_key(&(opcode as u8)),
            "no matching representative expression found for {opcode:?} in focused resources"
        );
    }

    samples.report();
    tracing::info!(
        original_crash_tag = %original_tag,
        representative_technique_tags =
            ?representative_techniques.map(|(tag, opcode)| (tag.to_string(), opcode)),
        representative_const_scope_tag = %const_scope_tag,
        "Focused TFX semantic diagnostics complete"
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

fn format_reference_checks(checks: &[ReferenceCheck]) -> String {
    if checks.is_empty() {
        return "none".to_string();
    }
    checks
        .iter()
        .map(|check| {
            format!(
                "offset=0x{:X} opcode={:?} kind={} index={} span={} bound={:?} valid={:?}",
                check.offset,
                check.opcode,
                check.kind,
                check.index,
                check.span,
                check.bound,
                check.valid
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

fn format_stack_issues(issues: &[StackIssue]) -> String {
    if issues.is_empty() {
        return "none".to_string();
    }
    issues
        .iter()
        .map(|issue| {
            format!(
                "offset=0x{:X} opcode={:?} depth={} required={}",
                issue.offset, issue.opcode, issue.depth, issue.required
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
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
    original_crash_expression: Option<&SemanticExpression>,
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
    if let Some(expression) = original_crash_expression {
        report_original_crash_expression(expression);
    } else {
        tracing::error!(
            tag = format!("0x{ORIGINAL_CRASH_SCOPE_TAG:08X}"),
            stage = ?ShaderStage::Vertex,
            "Original TFX crash expression was not found"
        );
    }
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
        CandidateParseOutcome, DecodeOutcome, RepresentativeFailureSamples, SemanticExpression,
        StrictParseSummary, ZeroMarkerExperiment, decode, failure_follows_opcode,
        parse_with_zero_marker, run_size_override_experiment, summarize_strict_parse,
        validate_semantics,
    };
    #[cfg(feature = "tfx-zero-boundary-prototype")]
    use super::{
        EXPECTED_CRASH_BYTECODE, ZeroBoundaryPrototypeOutcome,
        try_exact_crash_zero_boundary_prototype,
    };
    use deimos_render::tfx::expression_vm::opcodes::Opcode;

    fn semantic_expression(
        bytecode: &[u8],
        constant_count: usize,
        sampler_count: usize,
        output_count: Option<usize>,
    ) -> SemanticExpression {
        SemanticExpression {
            resource_id: "fixture".to_string(),
            tag: "fixture-tag".to_string(),
            stage: "Vertex".to_string(),
            bytecode: bytecode.to_vec(),
            constant_count,
            sampler_count,
            output_count,
            output_metadata_error: None,
        }
    }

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
    fn focused_sample_selection_requires_zero_after_requested_opcode() {
        let (sampler_failure, _) = decode(&[0x61, 0x00, 0x00]);
        let (object_channel_failure, _) = decode(&[0x62, 0x00, 0x00, 0x5E, 0x01, 0x00]);

        assert!(failure_follows_opcode(
            &sampler_failure,
            Opcode::PushSamplerState
        ));
        assert!(!failure_follows_opcode(
            &sampler_failure,
            Opcode::PushObjectChannelVector
        ));
        assert!(failure_follows_opcode(
            &object_channel_failure,
            Opcode::PushObjectChannelVector
        ));
    }

    #[cfg(feature = "tfx-zero-boundary-prototype")]
    #[test]
    fn zero_boundary_prototype_matches_only_the_exact_crash_resource() {
        assert!(matches!(
            try_exact_crash_zero_boundary_prototype(
                0x80A9A034,
                deimos_data::tfx::ShaderStage::Vertex,
                &EXPECTED_CRASH_BYTECODE
            ),
            ZeroBoundaryPrototypeOutcome::Applied { .. }
        ));
        assert_eq!(
            try_exact_crash_zero_boundary_prototype(
                0x80A9A035,
                deimos_data::tfx::ShaderStage::Vertex,
                &EXPECTED_CRASH_BYTECODE
            ),
            ZeroBoundaryPrototypeOutcome::NotApplicable
        );
        assert_eq!(
            try_exact_crash_zero_boundary_prototype(
                0x80A9A034,
                deimos_data::tfx::ShaderStage::Pixel,
                &EXPECTED_CRASH_BYTECODE
            ),
            ZeroBoundaryPrototypeOutcome::NotApplicable
        );
    }

    #[cfg(feature = "tfx-zero-boundary-prototype")]
    #[test]
    fn zero_boundary_prototype_rejects_unexpected_bytecode() {
        let mut unexpected = EXPECTED_CRASH_BYTECODE;
        unexpected[0] ^= 0x01;

        assert_eq!(
            try_exact_crash_zero_boundary_prototype(
                0x80A9A034,
                deimos_data::tfx::ShaderStage::Vertex,
                &unexpected
            ),
            ZeroBoundaryPrototypeOutcome::Rejected("bytecode signature mismatch")
        );
        assert_eq!(
            try_exact_crash_zero_boundary_prototype(
                0x80A9A034,
                deimos_data::tfx::ShaderStage::Vertex,
                &EXPECTED_CRASH_BYTECODE[..75]
            ),
            ZeroBoundaryPrototypeOutcome::Rejected("unexpected bytecode length")
        );
    }

    #[cfg(feature = "tfx-zero-boundary-prototype")]
    #[test]
    fn zero_boundary_prototype_has_no_effect_on_other_resources() {
        let original = EXPECTED_CRASH_BYTECODE;
        let input = original;

        let result = try_exact_crash_zero_boundary_prototype(
            0x80A9A035,
            deimos_data::tfx::ShaderStage::Vertex,
            &input,
        );

        assert_eq!(result, ZeroBoundaryPrototypeOutcome::NotApplicable);
        assert_eq!(input, original);
    }

    #[cfg(feature = "tfx-zero-boundary-prototype")]
    #[test]
    fn zero_boundary_prototype_decodes_only_a_transformed_copy() {
        let original = EXPECTED_CRASH_BYTECODE;
        let (transformed, decoded_instruction_count) = match try_exact_crash_zero_boundary_prototype(
            0x80A9A034,
            deimos_data::tfx::ShaderStage::Vertex,
            &original,
        ) {
            ZeroBoundaryPrototypeOutcome::Applied {
                transformed_bytecode,
                decoded_instruction_count,
            } => (transformed_bytecode, decoded_instruction_count),
            outcome => panic!("expected structural prototype success, got {outcome:?}"),
        };

        let expected_transformed = [&original[..24], &original[25..]].concat();
        assert_eq!(transformed, expected_transformed);
        assert_eq!(transformed.len(), 75);
        assert_eq!(decoded_instruction_count, 32);
        assert!(matches!(decode(&transformed).0, DecodeOutcome::Decoded));
        assert_eq!(original, EXPECTED_CRASH_BYTECODE);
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
                semantic_expression(bytecode, constants, samplers, Some(16)),
                &outcome,
            );
            assert!(samples.by_opcode.contains_key(&(expected_opcode as u8)));
        }

        let later_sampler_failure = [0x61, 0x00, 0x00, 0x0F];
        let (outcome, _) = decode(&later_sampler_failure);
        samples.capture(
            semantic_expression(&later_sampler_failure, 0, 1, Some(16)),
            &outcome,
        );

        assert_eq!(samples.by_opcode.len(), 3);
        assert_eq!(
            samples
                .by_opcode
                .get(&(Opcode::PushSamplerState as u8))
                .unwrap()
                .expression
                .resource_id,
            "fixture"
        );
    }

    #[test]
    fn representative_sample_windows_are_bounded_and_include_operand_metadata() {
        let mut bytecode = vec![0x0F; 40];
        bytecode.extend([0x42, 0x07, 0x00]);
        bytecode.extend([0x0F; 18]);
        let (outcome, _) = decode(&bytecode);
        let mut samples = RepresentativeFailureSamples::default();

        samples.capture(semantic_expression(&bytecode, 8, 0, Some(16)), &outcome);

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
        let marker = parse_with_zero_marker(&bytecode);
        assert_eq!(
            marker.experiment,
            ZeroMarkerExperiment {
                marker_offsets: vec![2, 6],
                additional_unsupported: vec![],
                truncated_instruction: None,
                skipped_zero_bytes: 2,
                reached_end: true,
            }
        );
        assert_eq!(
            marker
                .instructions
                .iter()
                .map(|instruction| instruction.opcode)
                .collect::<Vec<_>>(),
            [Opcode::PushSamplerState, Opcode::Unknown0x57, Opcode::Rand]
        );
    }

    #[test]
    fn zero_marker_experiment_does_not_skip_zero_operands() {
        let bytecode = [0x42, 0x00, 0x0F];

        assert!(summarize_strict_parse(&bytecode).reached_end);
        assert_eq!(
            parse_with_zero_marker(&bytecode).experiment,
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
            parse_with_zero_marker(&unknown_bytecode).experiment,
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
            parse_with_zero_marker(&truncated_bytecode).experiment,
            ZeroMarkerExperiment {
                marker_offsets: vec![5],
                additional_unsupported: vec![],
                truncated_instruction: Some((6, 0x62, 5, 1)),
                skipped_zero_bytes: 1,
                reached_end: false,
            }
        );
    }

    #[test]
    fn semantic_checks_validate_references_and_model_supported_stack_effects() {
        let bytecode = [0x42, 0x00, 0x61, 0x00, 0x00, 0x53, 0x00];
        let expression = semantic_expression(&bytecode, 1, 1, Some(1));
        let marker = parse_with_zero_marker(&bytecode);
        let semantic = validate_semantics(&expression, &marker.instructions, &marker.experiment);

        assert!(marker.experiment.reached_end);
        assert_eq!(semantic.constant_references.valid, 1);
        assert_eq!(semantic.sampler_references.valid, 1);
        assert_eq!(semantic.output_references.valid, 1);
        assert_eq!(semantic.unsupported_interpreter_count, 1);
        assert_eq!(semantic.stack_underflow_count, 0);
        assert_eq!(semantic.stack_overflow_count, 0);
        assert_eq!(semantic.stack_final_depth, Some(1));
    }

    #[test]
    fn semantic_checks_report_invalid_ranges_and_stack_underflow() {
        let bytecode = [0x42, 0x02, 0x0C, 0x53, 0x03];
        let expression = semantic_expression(&bytecode, 2, 0, Some(2));
        let marker = parse_with_zero_marker(&bytecode);
        let semantic = validate_semantics(&expression, &marker.instructions, &marker.experiment);

        assert_eq!(semantic.constant_references.invalid, 1);
        assert_eq!(semantic.output_references.invalid, 1);
        assert_eq!(semantic.empty_stack_pop_count, 1);

        let underflow_bytecode = [0x0C];
        let underflow_expression = semantic_expression(&underflow_bytecode, 0, 0, Some(0));
        let underflow_marker = parse_with_zero_marker(&underflow_bytecode);
        let underflow = validate_semantics(
            &underflow_expression,
            &underflow_marker.instructions,
            &underflow_marker.experiment,
        );
        assert_eq!(underflow.stack_underflow_count, 1);
        assert!(!underflow.stack_tracking_complete);
    }
}
