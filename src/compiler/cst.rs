//! The concrete syntax tree: every character of the source, whitespace and
//! comments included, in a rowan tree. The parser builds it alongside the
//! AST; editors use it for formatting and to find what's at a position.

/// The kinds of tokens and nodes in the tree.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u16)]
pub enum SyntaxKind {
    // Tokens.
    Whitespace,
    Comment,
    Ident,
    Keyword,
    Int,
    Float,
    Str,
    /// An operator or punctuation: `+`, `->`, `{`.
    Op,
    /// A character no token starts with, or an unterminated string.
    ErrorToken,

    // Nodes.
    SourceFile,
    Import,
    ImportItem,
    Record,
    RecordField,
    Fn,
    ParamList,
    Param,
    Type,
    Block,
    AssignStmt,
    SetStmt,
    ExprStmt,
    IfStmt,
    WhileStmt,
    ForStmt,
    ReturnStmt,
    BreakStmt,
    ContinueStmt,
    TryStmt,
    Catch,
    Finally,
    ThrowStmt,
    Literal,
    NameRef,
    UnaryExpr,
    BinaryExpr,
    CallExpr,
    ArgList,
    /// `name: value`, in an argument list.
    NamedArg,
    MethodCallExpr,
    FieldExpr,
    IndexExpr,
    ParenExpr,
    ListExpr,
    MapExpr,
    MapEntry,
    RecordExpr,
    RecordExprField,
    /// Source that doesn't parse, kept so the tree still holds all of it.
    Error,
}

impl SyntaxKind {
    pub fn is_trivia(self) -> bool {
        matches!(self, SyntaxKind::Whitespace | SyntaxKind::Comment)
    }
}

impl From<SyntaxKind> for rowan::SyntaxKind {
    fn from(kind: SyntaxKind) -> Self {
        Self(kind as u16)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Torva {}

impl rowan::Language for Torva {
    type Kind = SyntaxKind;

    fn kind_from_raw(raw: rowan::SyntaxKind) -> SyntaxKind {
        assert!(raw.0 <= SyntaxKind::Error as u16);
        // SAFETY: SyntaxKind is repr(u16), and raw is one of its values.
        unsafe { std::mem::transmute::<u16, SyntaxKind>(raw.0) }
    }

    fn kind_to_raw(kind: SyntaxKind) -> rowan::SyntaxKind {
        kind.into()
    }
}

pub type SyntaxNode = rowan::SyntaxNode<Torva>;
pub type SyntaxToken = rowan::SyntaxToken<Torva>;
pub type SyntaxElement = rowan::SyntaxElement<Torva>;
