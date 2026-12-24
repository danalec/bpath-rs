use core::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BpathError {
    InvalidWeight,
    VertexOutOfBounds,
    NoSeeds,
    BadSource(u32),
    DuplicateSeed(u32),
    InvalidSeedPotentials,
    BadBudget,
    BadTarget(u32),
    Truncated,
}

impl fmt::Display for BpathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWeight => f.write_str("edge weight must be finite and non-negative"),
            Self::VertexOutOfBounds => f.write_str("vertex index out of bounds"),
            Self::NoSeeds => f.write_str("seed slice must not be empty"),
            Self::BadSource(v) => write!(f, "source vertex {v} is outside [0, n)"),
            Self::DuplicateSeed(v) => write!(f, "duplicate seed vertex {v}"),
            Self::InvalidSeedPotentials => {
                f.write_str("seed_d must match seeds.len() and contain no NaN or -inf")
            }
            Self::BadBudget => f.write_str("budget must not be NaN"),
            Self::BadTarget(v) => write!(f, "target vertex {v} is outside [0, n)"),
            Self::Truncated => f.write_str("ring window overflowed or output truncated"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for BpathError {}
