//! Test helpers that compile WGSL with naga, wgpu's shader compiler, on the CPU.
//!
//! A uniform written from Rust is read by the shader at the offsets WGSL's
//! layout rules give its struct, which can differ from `#[repr(C)]`: a `vec3`
//! aligns to 16 bytes, and a struct rounds up to its largest alignment. A
//! mismatch doesn't fail anywhere; the shader just reads the wrong bytes. These
//! helpers let tests compare both layouts field by field, and catch shader
//! compile errors in `cargo test` instead of at startup.

/// Parses and validates `source`, panicking with naga's message on an error.
pub fn compile(source: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("WGSL parse error:\n{}", error.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("WGSL validation error:\n{error:?}"));
    module
}

/// The size of struct `name` in `module` and its members' names and byte offsets.
pub fn struct_layout(module: &naga::Module, name: &str) -> (u32, Vec<(String, u32)>) {
    module
        .types
        .iter()
        .find_map(|(_, ty)| match &ty.inner {
            naga::TypeInner::Struct { members, span } if ty.name.as_deref() == Some(name) => {
                let members = members
                    .iter()
                    .map(|member| (member.name.clone().unwrap_or_default(), member.offset))
                    .collect();
                Some((*span, members))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("no struct {name} in the shader"))
}

/// Byte offset of each named member, as `struct_layout` lists them, for
/// comparing with [`std::mem::offset_of`] on the Rust side.
pub fn offsets(members: &[(String, u32)], names: &[&str]) -> Vec<u32> {
    names
        .iter()
        .map(|name| {
            members
                .iter()
                .find(|(member, _)| member == name)
                .map(|&(_, offset)| offset)
                .unwrap_or_else(|| panic!("no member {name}"))
        })
        .collect()
}
