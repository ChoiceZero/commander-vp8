# commander-vp8

An experimental VP8 encoder for sharing desktops, written in Rust from [RFC 6386](https://www.rfc-editor.org/rfc/rfc6386), without dependencies. It makes standard VP8, so every VP8 decoder shows it. [Commander](https://github.com/ChoiceZero/commander) uses it.

- What did not change costs next to nothing.
- What scrolled or was dragged is found by how it looks, not by trying out distances.
- A sudden change goes out coarse at once and gets sharp with the next pictures.
- It never holds pictures back: one goes in, one comes out.
- It uses one thread for most pictures of a desktop. `threads` is the most it may use, when a lot changes at once.

## Build and test

```sh
cargo build --release   # target/release/libcommander_vp8.so, .dylib or commander_vp8.dll
cargo test
python3 test.py         # needs ffmpeg: random clips must decode to exactly the pixels the encoder expects
```

It needs Rust 1.88. With AVX2 it is faster, and it checks for that itself.

## Use

The library has a C interface. [`src/lib.rs`](src/lib.rs) describes it, and [`test.py`](test.py) calls it from Python.

```c
void     *vp8_new(uint32_t width, uint32_t height, uint32_t threads);  // NULL if the size is impossible
void      vp8_free(void *encoder);

// Takes BGRx (uv is NULL) or NV12. Returns how many bytes there are at *out, until the next call, or -1.
// *whole: 1 asks for a whole picture. Afterwards it says whether this is one.
ptrdiff_t vp8_encode(void *encoder, const uint8_t *y, size_t y_size, size_t y_stride,
                     const uint8_t *uv, size_t uv_size, size_t uv_stride,
                     uint32_t kbps, double seconds, int32_t *whole, const uint8_t **out);
```

`seconds` is when the picture was taken, on any clock that only goes forward. Use an encoder from one thread at a time.

## How it compares

Averages of five clips (scrolling, dragging a window, typing, switching windows, film) at 1920 × 1080, one picture at a time, on a processor with 6 cores, an Intel UHD 630 and an NVIDIA GTX 1050. Time and processor time are per picture at a limit of 20 Mbit/s. Quality is the PSNR of the brightness.

| Encoder | Time | Processor time | Quality, 20 Mbit/s | Quality, 4 Mbit/s |
|---|---|---|---|---|
| **This one (VP8)** | 7.3 ms | 10.2 ms | 42.0 dB | 30.8 dB |
| libvpx (VP8) | 8.1 ms | 19.2 ms | 37.2 dB | 29.5 dB, but took 8.1 Mbit/s |
| libvpx (VP9) | 11.4 ms | 33.1 ms | 41.9 dB | 31.9 dB |
| libaom (AV1) | 13.8 ms | 47.1 ms | 39.4 dB | 32.1 dB |
| OpenH264 | 15.9 ms | 18.9 ms | 39.0 dB | 36.6 dB |
| x264 | 8.7 ms | 23.5 ms | 43.3 dB | 29.9 dB |
| x265 | 19.4 ms | 64.2 ms | 40.2 dB | 29.4 dB |
| Intel chip (VP8) | 22.8 ms | 10.8 ms | 42.8 dB | 35.0 dB |
| NVENC (H.264) | 5.5 ms | 5.7 ms | 42.0 dB | 30.3 dB |
| NVENC (H.265) | 6.7 ms | 7.0 ms | 42.8 dB | 33.0 dB |

Each encoder ran with one setup for live video, so other settings may change the order. The times of the chips include copying the picture to them.

## Limits

- It predicts only from the last picture, and brightness moves by whole pixels. Film takes more bits than it should.
- With little data to spend, a switch to another window stays coarse for longer than with other encoders.
- It is experimental. The decoders of ffmpeg and libvpx show its pictures exactly, and Chrome plays them. Safari, Firefox and phones are not tested.

## License

[GPL-3.0](LICENSE). The tables of the format come from RFC 6386, under [its own license](licenses/RFC-6386.txt).

Google grants a [royalty-free license](https://www.webmproject.org/license/bitstream/) for its own patents on VP8. It does not cover patents of others, and nobody has checked this encoder for them.
