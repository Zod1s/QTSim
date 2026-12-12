use crate::types;
use plotpy::StrError;
use thiserror::Error;

#[derive(Copy, Clone, Debug, Error)]
pub enum SolverError {
    #[error("Error, found shape {0:?}, expected shape {1:?}")]
    ShapeError((usize, usize), (usize, usize)),
    #[error("Error, the given matrix is not square, with {0} rows and {1} cols")]
    NotSquareError(usize, usize),
    #[error("Error, the given time step {0} is not positive")]
    NotPositiveDt(f64),
    #[error("Error, the given measurement efficiency {0} is not valid since it is not in the interval [0, 1]")]
    InvalidEfficiency(f64),
    #[error("Error, the given matrix is not hermitian")]
    NotHermitian,
    #[error("Error, the given matrix is not positive semidefinite")]
    NotPositiveSemidefinite,
    #[error("Error, the given matrix has trace {0}, which is different from 1")]
    NotUnitTrace(f64),
    #[error("Error, the final time of the simulation cannot be negative")]
    NegativeFinalTime,
    #[error("Error, the noise operators have incompatible noise shapes")]
    IncompatibleNoiseShapes,
    #[error("Error, some of the noise operators are not square")]
    NotSquareNoises,
    #[error("Error, the number of etas, {0}, is different from the number of ls, {1}")]
    NoiseEfficiencyMismatch(usize, usize),
    #[error("Error encountered while plotting")]
    PlotError,
    #[error("Error, the iterator was empty")]
    EmptyIterator,
    #[error("Error, a Bloch vector must have 3 components, found {0}")]
    BlochSizeError(usize),
    #[error("Error, a Bloch vector must have norm less than 1, the given one has norm {0}")]
    BlochNormError(f64),
    #[error("{0}")]
    PlotPyError(&'static str),
    #[error("IO Error")]
    IoError,
    #[error("Non asymptotically stable matrix")]
    NonAsymptoticallyStableError,
    #[error("Non positive definite matrix")]
    NonPositiveDefiniteError,
    #[error("Lapack error: {0}")]
    LapackError(i32),
}

impl From<StrError> for SolverError {
    fn from(value: StrError) -> Self {
        Self::PlotPyError(value)
    }
}

impl From<std::io::Error> for SolverError {
    fn from(value: std::io::Error) -> Self {
        eprintln!("{}", value);
        Self::IoError
    }
}

pub fn lapackerror(info: i32) -> types::SolverResult<()> {
    if info >= 0 {
        Ok(())
    } else {
        Err(SolverError::LapackError(info))
    }
}
