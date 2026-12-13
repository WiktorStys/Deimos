use std::borrow::Cow;

use deimos_data::tfx::ShaderStage;
use tiger_pkg::TagHash;

#[cfg(feature = "tfx-zero-boundary-prototype")]
use super::expression_vm::opcodes::OpcodeIterator;

#[cfg(feature = "tfx-zero-boundary-prototype")]
const CRASH_SCOPE_TAG: u32 = 0x80A9A034;
#[cfg(feature = "tfx-zero-boundary-prototype")]
const CRASH_STAGE: ShaderStage = ShaderStage::Vertex;
#[cfg(feature = "tfx-zero-boundary-prototype")]
const CRASH_FAILURE_OFFSET: usize = 24;

pub const EXPECTED_CRASH_BYTECODE: &[u8; 76] = &[
    0x4C, 0x02, 0x1A, 0x55, 0x00, 0x4C, 0x02, 0x0E, 0x55, 0x04, 0x4C, 0x02, 0x12, 0x55, 0x08, 0x4A,
    0x02, 0x00, 0x4A, 0x02, 0x01, 0x0C, 0x42, 0x00, 0x00, 0x4A, 0x02, 0x00, 0x4A, 0x02, 0x01, 0x0C,
    0x04, 0x0D, 0x53, 0x0C, 0x4B, 0x02, 0x01, 0x53, 0x0D, 0x4B, 0x02, 0x02, 0x53, 0x0E, 0x4B, 0x02,
    0x03, 0x53, 0x0F, 0x4C, 0x02, 0x0A, 0x55, 0x10, 0x4B, 0x02, 0x04, 0x53, 0x14, 0x4B, 0x02, 0x05,
    0x53, 0x15, 0x4B, 0x02, 0x46, 0x53, 0x16, 0x4C, 0x02, 0x3E, 0x55, 0x17,
];

pub fn runtime_bytecode<'a>(
    source_tag: TagHash,
    stage: ShaderStage,
    original: &'a [u8],
    resource_id: &str,
) -> Cow<'a, [u8]> {
    #[cfg(feature = "tfx-zero-boundary-prototype")]
    {
        match transform_exact_crash_expression(source_tag, stage, original) {
            PrototypeResult::NotTarget => Cow::Borrowed(original),
            PrototypeResult::Rejected(reason) => {
                tracing::warn!(
                    resource_id,
                    tag = %source_tag,
                    stage = ?stage,
                    reason,
                    "TFX compatibility prototype did not match; using original bytecode"
                );
                Cow::Borrowed(original)
            }
            PrototypeResult::Applied {
                bytecode,
                instruction_count,
            } => {
                tracing::info!(
                    resource_id,
                    tag = %source_tag,
                    stage = ?stage,
                    original_len = original.len(),
                    transformed_len = bytecode.len(),
                    decoded_instructions = instruction_count,
                    "Applied experimental TFX compatibility bytecode copy"
                );
                Cow::Owned(bytecode)
            }
        }
    }

    #[cfg(not(feature = "tfx-zero-boundary-prototype"))]
    {
        let _ = (source_tag, stage, resource_id);
        Cow::Borrowed(original)
    }
}

#[cfg(feature = "tfx-zero-boundary-prototype")]
enum PrototypeResult {
    NotTarget,
    Rejected(&'static str),
    Applied {
        bytecode: Vec<u8>,
        instruction_count: usize,
    },
}

#[cfg(feature = "tfx-zero-boundary-prototype")]
fn transform_exact_crash_expression(
    source_tag: TagHash,
    stage: ShaderStage,
    original: &[u8],
) -> PrototypeResult {
    if source_tag.0 != CRASH_SCOPE_TAG || stage != CRASH_STAGE {
        return PrototypeResult::NotTarget;
    }
    if original.len() != EXPECTED_CRASH_BYTECODE.len() {
        return PrototypeResult::Rejected("unexpected bytecode length");
    }
    if original != EXPECTED_CRASH_BYTECODE {
        return PrototypeResult::Rejected("bytecode signature mismatch");
    }
    if !matches!(
        strict_instruction_count(original),
        Err(CRASH_FAILURE_OFFSET)
    ) || original.get(CRASH_FAILURE_OFFSET) != Some(&0)
    {
        return PrototypeResult::Rejected("strict failure did not match 0x00 at offset 24");
    }

    let mut transformed = Vec::with_capacity(original.len() - 1);
    transformed.extend_from_slice(&original[..CRASH_FAILURE_OFFSET]);
    transformed.extend_from_slice(&original[CRASH_FAILURE_OFFSET + 1..]);

    match strict_instruction_count(&transformed) {
        Ok(instruction_count) => PrototypeResult::Applied {
            bytecode: transformed,
            instruction_count,
        },
        Err(_) => {
            PrototypeResult::Rejected("transformed copy did not structurally decode to the end")
        }
    }
}

#[cfg(feature = "tfx-zero-boundary-prototype")]
fn strict_instruction_count(bytecode: &[u8]) -> Result<usize, usize> {
    let mut offset = 0;
    let mut instruction_count = 0;
    for instruction in OpcodeIterator::new(bytecode) {
        match instruction {
            Ok((opcode, _)) => {
                offset += opcode.size();
                instruction_count += 1;
            }
            Err(_) => return Err(offset),
        }
    }

    if offset == bytecode.len() {
        Ok(instruction_count)
    } else {
        Err(offset)
    }
}
