use core::fmt;

/// Error conditions returned by `bpath` graph construction and solver entry points.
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
        f.write_str(match self {
            Self::InvalidWeight => return write!(f, "edge weight must be finite and non-negative"),
            Self::VertexOutOfBounds => return write!(f, "vertex index out of bounds"),
            Self::NoSeeds => return write!(f, "seed slice must not be empty"),
            Self::BadSource(v) => return write!(f, "source vertex {v} is outside [0, n)"),
            Self::DuplicateSeed(v) => return write!(f, "duplicate seed vertex {v}"),
            Self::InvalidSeedPotentials => {
                "seed_d must match seeds.len() and contain no NaN or -inf"
            }
            Self::BadBudget => "budget must not be NaN",
            Self::BadTarget(v) => return write!(f, "target vertex {v} is outside [0, n)"),
            Self::Truncated => "ring window overflowed or output truncated",
        })
    }
}

#[cfg(feature = "std")]
impl std::error::Error for BpathError {}
