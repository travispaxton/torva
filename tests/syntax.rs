use torva::cst::SyntaxKind;
use torva::syntax_tree;

/// The tree holds every character of `source`, in order.
fn lossless(source: &str) {
    let (tree, _) = syntax_tree(source);
    assert_eq!(tree.to_string(), source);
}

#[test]
fn keeps_every_character() {
    for example in [
        "examples/collatz.tv",
        "examples/host.tv",
        "examples/pfib.tv",
    ] {
        lossless(&std::fs::read_to_string(example).unwrap());
    }
    lossless("");
    lossless("   // only a comment\n\n");
    lossless("fn main() {\n    x = [1, 2,\n         3] // three\n    return x\n}\n");
    lossless("fn main() {\n    x = `\n  two\n    lines`\n}\n");
    lossless("fn main() {\n    x = \"a ${b + \"c ${d}\"} e\"\n}\n");
}

#[test]
fn keeps_what_does_not_parse() {
    for source in [
        "fn main() {\n    x = \n    y = 1\n}",
        "fn main() { account. }",
        "fn main() {\n    s = \"unterminated\n}",
        "fn main() { x = 1 @ 2 }",
        "fn (",
        "record { a: int",
        "fn f() {\n    if x {\n",
        "}}} fn main() {}",
        "fn main() { x = Account { id: 1 } }",
        "fn main() {\n    s = `unterminated\n}",
    ] {
        let (tree, errors) = syntax_tree(source);
        assert_eq!(tree.to_string(), source);
        assert!(
            !errors.is_empty() || source.contains("Account"),
            "{source:?}"
        );
    }
}

#[test]
fn builds_nodes() {
    let source = "from math import sqrt\n\
                  record Point { x: float, y: float }\n\
                  // The distance from the origin.\n\
                  fn length(p: Point) -> float {\n    \
                      return sqrt(p.x * p.x + p.y * p.y)\n\
                  }\n";
    let (tree, errors) = syntax_tree(source);
    assert!(errors.is_empty(), "{errors:?}");
    let kinds: Vec<SyntaxKind> = tree.children().map(|n| n.kind()).collect();
    assert_eq!(
        kinds,
        [SyntaxKind::Import, SyntaxKind::Record, SyntaxKind::Fn]
    );
    let function = tree.children().nth(2).unwrap();
    // The comment before the function stays outside it.
    assert!(function.text().to_string().starts_with("fn length"));
    let kinds: Vec<SyntaxKind> = function.descendants().map(|n| n.kind()).collect();
    for kind in [
        SyntaxKind::ParamList,
        SyntaxKind::Param,
        SyntaxKind::Type,
        SyntaxKind::Block,
        SyntaxKind::ReturnStmt,
        SyntaxKind::CallExpr,
        SyntaxKind::ArgList,
        SyntaxKind::BinaryExpr,
        SyntaxKind::FieldExpr,
        SyntaxKind::NameRef,
    ] {
        assert!(kinds.contains(&kind), "no {kind:?} in {kinds:?}");
    }
    // `p.x * p.x + p.y * p.y` is a sum of products.
    let sum = function
        .descendants()
        .find(|n| n.kind() == SyntaxKind::BinaryExpr)
        .unwrap();
    assert_eq!(sum.text().to_string(), "p.x * p.x + p.y * p.y");
    let products: Vec<String> = sum
        .children()
        .filter(|n| n.kind() == SyntaxKind::BinaryExpr)
        .map(|n| n.text().to_string())
        .collect();
    assert_eq!(products, ["p.x * p.x", "p.y * p.y"]);
}

#[test]
fn wraps_errors() {
    let source = "fn main() {\n    x = )\n    y = 1\n}";
    let (tree, errors) = syntax_tree(source);
    assert_eq!(errors.len(), 1);
    assert_eq!(
        errors[0].to_string(),
        "line 2: expected an expression, found ')'"
    );
    let block = tree
        .descendants()
        .find(|n| n.kind() == SyntaxKind::Block)
        .unwrap();
    let kinds: Vec<SyntaxKind> = block.children().map(|n| n.kind()).collect();
    assert_eq!(kinds, [SyntaxKind::Error, SyntaxKind::AssignStmt]);
}

const MESSY: &str = "\n\nfrom torva import log\nfrom torva import math\nrecord   Point{x:int,y :float?}\n// The length.\nfn length( p:Point )->float{\n    total=p.x*p.x+  -1\n        if total>0{log.info( \"big\" )}else{\n      return math.abs( total )   // negative  \n    }\n\n\n    xs=[1,2,\n3]\n    m:map[str,list[int]]={\"a\":[1],\"b\":[]}\n    n = total +\n        1\n    return(1.5)\n}\nfn other(){ }";

#[test]
fn formats() {
    assert_eq!(
        torva::format(MESSY).unwrap(),
        "from torva import log
from torva import math

record Point { x: int, y: float? }

// The length.
fn length(p: Point) -> float {
    total = p.x * p.x + -1
    if total > 0 { log.info(\"big\") } else {
        return math.abs(total) // negative
    }

    xs = [1, 2,
        3]
    m: map[str, list[int]] = { \"a\": [1], \"b\": [] }
    n = total +
        1
    return (1.5)
}

fn other() {}
"
    );
}

/// The tokens a source lexes to, and where lines break between them.
fn shape(source: &str) -> Vec<(String, bool)> {
    let (tree, _) = syntax_tree(source);
    let mut shape = Vec::new();
    let mut broke = false;
    for token in tree
        .descendants_with_tokens()
        .filter_map(|e| e.into_token())
    {
        match token.kind() {
            SyntaxKind::Whitespace => broke |= token.text().contains('\n'),
            SyntaxKind::Comment => shape.push((token.text().trim_end().to_string(), broke)),
            _ => shape.push((token.text().to_string(), broke)),
        }
        if token.kind() != SyntaxKind::Whitespace {
            broke = false;
        }
    }
    shape
}

#[test]
fn formatting_keeps_meaning_and_settles() {
    let mut sources = vec![MESSY.to_string(), String::new(), "// only\n".into()];
    for example in [
        "examples/collatz.tv",
        "examples/host.tv",
        "examples/pfib.tv",
    ] {
        sources.push(std::fs::read_to_string(example).unwrap());
    }
    for source in sources {
        let formatted = torva::format(&source).unwrap();
        // The same tokens, with lines breaking between the same ones, except
        // before the first and top-level items.
        let (before, after) = (shape(&source), shape(&formatted));
        assert_eq!(before.len(), after.len());
        for (i, ((a, a_broke), (b, b_broke))) in before.iter().zip(&after).enumerate() {
            assert_eq!(a, b);
            let item = ["fn", "record"].contains(&a.as_str());
            assert!(a_broke == b_broke || item || i == 0, "{a}");
        }
        assert_eq!(torva::format(&formatted).unwrap(), formatted);
    }
}

#[test]
fn does_not_format_what_does_not_parse() {
    let error = torva::format("fn f() {\n    x = )\n}").unwrap_err();
    assert_eq!(
        error.to_string(),
        "line 2: expected an expression, found ')'"
    );
}

#[test]
fn deep_interpolation_is_refused() {
    let depth = 200;
    let source = format!(
        "fn f() -> str {{ return {}1{} }}",
        "\"${".repeat(depth),
        "}\"".repeat(depth)
    );
    let error = torva::format(&source).unwrap_err();
    assert!(error.to_string().contains("nest too deeply"), "{error}");
}

#[test]
fn closes_blocks_on_their_own_lines() {
    let source = "fn f(xs: list[int]) {\n    for x in xs {\n        log(x) } }\n\nfn g() { if true { h() } }\n";
    assert_eq!(
        torva::format(source).unwrap(),
        "fn f(xs: list[int]) {\n    for x in xs {\n        log(x)\n    }\n}\n\nfn g() { if true { h() } }\n"
    );
}

#[test]
fn separates_statements() {
    for source in [
        "fn f() { g() g() }",
        "fn f() { x = 1 g() }",
        "fn f(xs: list[int]) {\n    for x in xs {\n        g()\n    } return\n}",
        "fn f() {\n    g(`\n    `) g()\n}",
    ] {
        let wanted = "expected a new line or ; between statements";
        // Compiling, and in an editor's tree, which goes on past it.
        let error = torva::compile(&format!("fn g() {{}}\n{source}"))
            .err()
            .expect("an error");
        assert!(error.to_string().contains(wanted), "{source}: {error}");
        let (_, errors) = torva::syntax_tree(source);
        assert_eq!(errors.len(), 1, "{source}: {errors:?}");
        assert!(errors[0].to_string().contains(wanted), "{source}");
    }
    for source in [
        "fn f() { g(); g() }",
        "fn f() {\n    g()\n    g()\n}",
        "fn f(x: int) { if x > 1 { g() } else { g() } }",
        "fn f() { try { g() } catch e { g() } finally { g() } }",
        "fn f() { if true { return } }",
    ] {
        torva::compile(&format!("fn g() {{}}\n{source}")).unwrap();
    }
}
