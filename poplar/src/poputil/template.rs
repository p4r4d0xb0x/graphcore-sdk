//! Rust reimplementation of `poputil::templateVertex` and `templateVertexParams` (VertexTemplates.hpp).
//! The CPU test compares the output with the C++ implementation through `shim/poputil.cc`.

/// One template argument. Rendering follows the header overloads: `bool` gives `true`/`false`,
/// integral values give their decimal text, strings are verbatim, and `Type` is the name that
/// `poplar::Type::toString` produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateArg<'a> {
    Bool(bool),
    Int(i64),
    Str(&'a str),
    Type(&'a str),
}

impl TemplateArg<'_> {
    fn render(&self) -> String {
        match self {
            Self::Bool(true) => "true".to_owned(),
            Self::Bool(false) => "false".to_owned(),
            Self::Int(value) => value.to_string(),
            Self::Str(text) | Self::Type(text) => (*text).to_owned(),
        }
    }
}

/// `templateVertexParams(true, args...)`: empty for no arguments, otherwise `<a,b,...>`.
pub fn template_vertex_params(args: &[TemplateArg<'_>]) -> String {
    if args.is_empty() {
        return String::new();
    }
    let rendered: Vec<String> = args.iter().map(TemplateArg::render).collect();
    format!("<{}>", rendered.join(","))
}

/// `templateVertex(name, args...)`.
pub fn template_vertex(name: &str, args: &[TemplateArg<'_>]) -> String {
    format!("{name}{}", template_vertex_params(args))
}

/// `templateVertexParams(bool first)` with no arguments: `""` when `first`, otherwise `">"`.
pub fn template_vertex_params_closing(first: bool) -> &'static str {
    if first {
        ""
    } else {
        ">"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use poplar_sys::bridge::poputil::ffi as cpp;

    #[test]
    fn template_vertex_bool_int_str_matches_cpp() {
        for (b, i) in [(true, -3_i64), (false, 0), (true, 42)] {
            let ours = template_vertex(
                "vtx",
                &[TemplateArg::Bool(b), TemplateArg::Int(i), TemplateArg::Str("float")],
            );
            let reference = cpp::template_vertex_bool_int_str("vtx", b, i, "float").expect("C++ templateVertex");
            assert_eq!(ours, reference, "bool={b} int={i}");
        }
    }

    #[test]
    fn template_vertex_type_matches_cpp() {
        // Element code 10 is f32 (see element.rs and shim/graph.cc `element_type`).
        let ours = template_vertex("vtx", &[TemplateArg::Type("float"), TemplateArg::Int(7)]);
        let reference = cpp::template_vertex_type_uint("vtx", 10, 7).expect("C++ templateVertex");
        assert_eq!(ours, reference);
    }

    #[test]
    fn template_vertex_without_args_and_closing_match_cpp() {
        assert_eq!(template_vertex("vtx", &[]), "vtx");
        for first in [true, false] {
            let reference = cpp::template_vertex_params_closing(first).expect("C++ templateVertexParams");
            assert_eq!(template_vertex_params_closing(first), reference, "first={first}");
        }
    }
}
