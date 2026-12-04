//! Safe array-layout checks. Strides count elements, not bytes.
use super::status::{Fault, Result};

/// Largest array rank that the ABI accepts.
pub(crate) const MAX_RANK: usize = 32;

/// Check a host span's byte count. Empty spans need no storage.
pub(crate) fn bytes<T>(len: usize) -> Result<usize> {
    let bytes = len
        .checked_mul(std::mem::size_of::<T>())
        .filter(|size| *size <= isize::MAX as usize)
        .ok_or_else(|| Fault::input("host byte span exceeds PTRDIFF_MAX"))?;
    Ok(bytes)
}

/// Describe validated nonnegative offsets into a host allocation.
pub(crate) struct Layout {
    pub(crate) shape: Vec<usize>,
    pub(crate) strides: Vec<usize>,
    pub(crate) count: usize,
}

impl Layout {
    /// Validate rank, element count, strides, and addressed bytes for `T`.
    /// Zero dimensions yield no addresses; rank zero yields offset zero.
    pub(crate) fn new<T>(
        shape: &[usize],
        strides: Option<&[isize]>,
        data_len: usize,
    ) -> Result<Self> {
        if shape.len() > MAX_RANK {
            return Err(Fault::input("array rank exceeds 32"));
        }
        bytes::<T>(data_len)?;
        // A zero dimension makes the logical product zero, regardless of order.
        let count = if shape.contains(&0) {
            0
        } else {
            shape
                .iter()
                .try_fold(1_usize, |n, dim| n.checked_mul(*dim))
                .ok_or_else(|| Fault::input("array shape product overflows"))?
        };
        bytes::<T>(count)?;
        let mut checked_strides = vec![0; shape.len()];
        if let Some(strides) = strides {
            if strides.len() != shape.len() {
                return Err(Fault::input("stride rank does not match shape"));
            }
            for (axis, stride) in strides.iter().enumerate() {
                if count != 0 && shape[axis] > 1 && *stride < 0 {
                    return Err(Fault::input("negative stride addresses before data"));
                }
                checked_strides[axis] = usize::try_from(*stride).unwrap_or(0);
            }
        } else if count != 0 {
            let mut stride = 1_usize;
            for axis in (0..shape.len()).rev() {
                checked_strides[axis] = stride;
                stride = stride
                    .checked_mul(shape[axis])
                    .ok_or_else(|| Fault::input("contiguous stride overflows"))?;
            }
        }
        if count != 0 {
            let max_offset = shape
                .iter()
                .zip(&checked_strides)
                .try_fold(0_usize, |sum, (dim, stride)| {
                    dim.checked_sub(1)?.checked_mul(*stride)?.checked_add(sum)
                })
                .ok_or_else(|| Fault::input("array stride span overflows"))?;
            if max_offset >= data_len {
                return Err(Fault::input("array stride addresses outside data_len"));
            }
            bytes::<T>(
                max_offset
                    .checked_add(1)
                    .ok_or_else(|| Fault::input("array stride span overflows"))?,
            )?;
        }
        Ok(Self {
            shape: shape.to_vec(),
            strides: checked_strides,
            count,
        })
    }

    /// Copy logical elements in row-major order from a validated host slice.
    ///
    /// Input: a host slice that `Layout::new` validated for every addressed element.
    /// Output: `count` elements. Element `linear` comes from the offset
    /// `sum over axes of index[axis] * strides[axis]`, where `index` is the row-major
    /// multi-index of `linear`. This sum defines the logical order.
    /// A row-major contiguous layout addresses `data[..count]` in order, so one slice copy
    /// gives the same elements. Other layouts advance the multi-index like an odometer and
    /// update a running offset, which avoids one division and one remainder per axis and element.
    pub(crate) fn gather<T: Copy>(&self, data: &[T]) -> Vec<T> {
        if self.count == 0 {
            return Vec::new();
        }
        if self.is_row_major_contiguous() {
            return data[..self.count].to_vec();
        }
        let rank = self.shape.len();
        let mut index = vec![0_usize; rank];
        let mut offset = 0_usize;
        let mut output = Vec::with_capacity(self.count);
        for _ in 0..self.count {
            output.push(data[offset]);
            // Increment the last axis. Carry into earlier axes when an axis wraps to zero.
            for axis in (0..rank).rev() {
                index[axis] += 1;
                offset += self.strides[axis];
                if index[axis] < self.shape[axis] {
                    break;
                }
                offset -= self.shape[axis] * self.strides[axis];
                index[axis] = 0;
            }
        }
        output
    }

    /// Return whether each axis with more than one entry has the row-major contiguous stride.
    /// Axes of length one never move the offset, so their strides do not matter.
    fn is_row_major_contiguous(&self) -> bool {
        let mut expected = 1_usize;
        for axis in (0..self.shape.len()).rev() {
            if self.shape[axis] > 1 && self.strides[axis] != expected {
                return false;
            }
            expected *= self.shape[axis];
        }
        true
    }
}
