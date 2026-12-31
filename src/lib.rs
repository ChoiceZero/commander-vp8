//! An experimental VP8 encoder for desktops. See encoder.rs for what it does. This is how to call it from C or Python.
#![allow(clippy::needless_range_loop)] // the numbers are positions in a block, and lead to more than one place
mod bits;
mod block;
mod encoder;
mod motion;
mod picture;
mod pool;
mod smooth;
mod tables;

use encoder::Encoder;
use picture::Source;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::slice::from_raw_parts;

/// Null if this size is impossible.
#[unsafe(no_mangle)]
pub extern "C" fn vp8_new(width: u32, height: u32, threads: u32) -> *mut Encoder {
    catch_unwind(|| Box::into_raw(Box::new(Encoder::new(width as usize, height as usize, threads as usize)))).unwrap_or(std::ptr::null_mut())
}

/// # Safety
/// `encoder` must come from `vp8_new`, and nothing may use it afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp8_free(encoder: *mut Encoder) {
    if !encoder.is_null() {
        catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(encoder) }))).ok();
    }
}

/// Compresses a picture. `uv` is null for BGRx, and the second plane for NV12. Returns how many bytes there are at
/// `out`, until the next call, or -1. `whole` says whether to make a whole picture, and then whether it is one.
///
/// # Safety
/// `encoder` must come from `vp8_new` and be used by one thread at a time. There must be `y_size` bytes at `y`, and
/// `uv_size` at `uv`. If `encoder` or `y` is null, this returns -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp8_encode(encoder: *mut Encoder, y: *const u8, y_size: usize, y_stride: usize, uv: *const u8, uv_size: usize,
                                    uv_stride: usize, kbps: u32, seconds: f64, whole: *mut i32, out: *mut *const u8) -> isize {
    if encoder.is_null() || y.is_null() {
        return -1;
    }
    let run = || unsafe {
        let y = from_raw_parts(y, y_size);
        let from = if uv.is_null() {
            Source::Bgrx { data: y, stride: y_stride }
        } else {
            Source::Nv12 { y, y_stride, uv: from_raw_parts(uv, uv_size), uv_stride }
        };
        let encoder = &mut *encoder;
        *whole = encoder.encode(from, *whole != 0, kbps as f64 * 1000.0, seconds) as i32;
        *out = encoder.out.as_ptr();
        encoder.out.len() as isize
    };
    catch_unwind(AssertUnwindSafe(run)).unwrap_or(-1)
}

/// What every decoder has to show now, for tests: y, u and v in whole macroblocks. Returns how many bytes that is.
///
/// # Safety
/// `encoder` must come from `vp8_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp8_picture(encoder: *const Encoder, out: *mut *const u8, q: *mut u32) -> usize {
    unsafe {
        *out = (*encoder).picture().as_ptr();
        *q = (*encoder).last_q as u32;
        (*encoder).picture().len()
    }
}
