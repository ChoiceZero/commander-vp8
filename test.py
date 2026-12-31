"""Random clips: ffmpeg's decoder must show exactly the pixels the encoder thinks it sent. Run: python3 test.py [CLIPS] [SEED]"""
import ctypes, random, struct, subprocess, sys
from pathlib import Path

NAME = {"win32": "commander_vp8.dll", "darwin": "libcommander_vp8.dylib"}.get(sys.platform, "libcommander_vp8.so")
vp8 = ctypes.CDLL(str(Path(__file__).resolve().parent / "target/release" / NAME))
pointer, size = ctypes.c_void_p, ctypes.c_size_t
vp8.vp8_new.restype, vp8.vp8_new.argtypes = pointer, [ctypes.c_uint32] * 3
vp8.vp8_free.restype, vp8.vp8_free.argtypes = None, [pointer]
vp8.vp8_encode.restype = ctypes.c_ssize_t
vp8.vp8_encode.argtypes = [pointer, ctypes.c_char_p, size, size, ctypes.c_char_p, size, size, ctypes.c_uint32, ctypes.c_double, pointer, pointer]
vp8.vp8_picture.restype, vp8.vp8_picture.argtypes = size, [pointer] * 3


def big(chance, width, height):
    """So much noise that the format cannot say how to predict it all, and then changes for several threads at once"""
    noise = chance.randbytes(width * height * 4)
    half = len(noise) // 2
    yield noise
    yield noise[:half] + noise[half + width * 4 * 5 + 28:] + noise[:width * 4 * 5 + 28]
    yield noise[:half] + bytes(half)


def clip(chance, width, height):
    """Pictures that scroll, stand still, change in places, or become something else"""
    dots = b"".join(chance.choice((bytes(4), b"\xff" * 4, chance.randbytes(4))) * chance.randint(1, 9) for _ in range(20_000))
    wide = width + 64
    page = memoryview(dots * (wide * (height + 200) * 4 // len(dots) + 1))[:wide * (height + 200) * 4]
    x = y = 0
    for _ in range(chance.randint(3, 14)):
        kind = chance.choice(("scroll", "still", "change", "noise", "flat"))
        if kind == "scroll":
            x, y = chance.randint(0, 64), min(200, y + chance.choice((1, 3, 40, 120, 200)))
        picture = b"".join(page[((y + line) * wide + x) * 4:][:width * 4] for line in range(height))
        if kind == "change":
            begin = chance.randrange(len(picture))
            picture = (picture[:begin] + chance.randbytes(3000) + picture[begin + 3000:])[:len(picture)]
        elif kind == "noise":
            picture = chance.randbytes(len(picture))
        elif kind == "flat":
            picture = bytes([chance.randrange(256)]) * len(picture)
        yield picture


def check(seed):
    chance = random.Random(seed)
    width, height = chance.choice(((chance.randint(1, 40), chance.randint(1, 40)), (chance.randint(1, 700), chance.randint(1, 400)), (640, 360)))
    threads, limit = chance.choice((1, 2, 4, 8)), chance.choice((50, 300, 2000, 20_000, 1_000_000))
    show(chance, width, height, threads, limit, chance.random() < 0.25, clip(chance, width, height))


def show(chance, width, height, threads, limit, nv12, pictures):
    encoder = vp8.vp8_new(width, height, threads)
    half, low = (width + 1) // 2, (height + 1) // 2
    across, down = (width + 15) // 16 * 16, (height + 15) // 16 * 16
    out, whole, q, seconds, stream, sent = pointer(), ctypes.c_int32(), ctypes.c_uint32(), 0.0, b"", []
    for number, picture in enumerate(pictures):
        y, y_stride, uv = (picture[:width * height], width, picture[-half * low * 2:].ljust(half * low * 2, b"\x80")) if nv12 else (picture, width * 4, None)
        whole.value, seconds = chance.random() < 0.05, seconds + chance.choice((0, 0.004, 0.0166, 0.05, 1))
        arguments = y_stride, uv, len(uv or b""), half * 2 if nv12 else 0, limit, seconds, ctypes.byref(whole), ctypes.byref(out)
        length = vp8.vp8_encode(encoder, y, len(y), *arguments)
        assert length > 0, "refused a good picture"
        stream += struct.pack("<IQ", length, number) + ctypes.string_at(out, length)
        data = memoryview(ctypes.string_at(out, vp8.vp8_picture(encoder, ctypes.byref(out), ctypes.byref(q))))
        for begin, stride, w, h in ((0, across, width, height), (across * down, across // 2, half, low), (across * down * 5 // 4, across // 2, half, low)):
            sent.append(b"".join(data[begin + stride * line:][:w] for line in range(h)))
    assert vp8.vp8_encode(None, y, len(y), *arguments) == -1, "took no encoder for one"
    vp8.vp8_free(encoder)
    head = b"DKIF" + struct.pack("<HH4sHHIIII", 0, 32, b"VP80", width, height, 60, 1, len(sent) // 3, 0)
    seen = subprocess.run(["ffmpeg", "-v", "error", "-c:v", "vp8", "-f", "ivf", "-i", "-", "-f", "rawvideo", "-fps_mode", "passthrough", "-"],
                          input=head + stream, capture_output=True, check=True).stdout
    assert seen == b"".join(sent), "the decoder shows something else"


print("Five messages about impossible sizes and a picture that is too small are part of the test:", file=sys.stderr, flush=True)
for impossible in ((0, 0), (0, 10), (16384, 10), (2**32 - 1, 2**32 - 1)):
    assert not vp8.vp8_new(*impossible, 1), impossible
small = vp8.vp8_new(2, 2, 1)
assert vp8.vp8_encode(small, bytes(16), 15, 8, None, 0, 0, 1000, 0, ctypes.byref(ctypes.c_int32()), ctypes.byref(pointer())) == -1, "took a picture that is too short"
vp8.vp8_free(small)
clips, first = [int(value) for value in sys.argv[1:]] + [100, 0][len(sys.argv) - 1:]
for seed in range(first, first + clips):
    try:
        check(seed)
    except Exception as error:
        raise SystemExit(f"clip {seed}: {error!r}")
show(random.Random(first), 7680, 4320, 8, 4_000_000, False, big(random.Random(first), 7680, 4320))
print(f"{clips} clips and a big one ok")
