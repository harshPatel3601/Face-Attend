"""
Pure-Python ISO-18004 QR Code (Byte mode, ECC Level L/M) SVG generator.
Produces crisp inline SVG QR codes with zero external dependencies or Pillow bloat.
"""

from html import escape

# GF(256) exp/log tables with primitive polynomial 0x11D
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator_poly(degree: int) -> list[int]:
    poly = [1]
    for i in range(degree):
        next_poly = [0] * (len(poly) + 1)
        factor = _GF_EXP[i]
        for j, coef in enumerate(poly):
            next_poly[j] ^= coef
            next_poly[j + 1] ^= _gf_mul(coef, factor)
        poly = next_poly
    return poly


def _rs_remainder(data: list[int], ec_count: int) -> list[int]:
    gen = _rs_generator_poly(ec_count)
    res = list(data) + [0] * ec_count
    for i in range(len(data)):
        coef = res[i]
        if coef != 0:
            for j in range(1, len(gen)):
                res[i + j] ^= _gf_mul(gen[j], coef)
    return res[len(data) :]


# Version specs for ECC Level L (enough for clean URL/token up to 271 bytes)
# (version, total_codewords, ec_per_block, group1_blocks, group1_data, group2_blocks, group2_data, align_coords)
_VERSION_SPECS = [
    (1, 26, 7, 1, 19, 0, 0, []),
    (2, 44, 10, 1, 34, 0, 0, [6, 18]),
    (3, 70, 15, 1, 55, 0, 0, [6, 22]),
    (4, 100, 20, 1, 80, 0, 0, [6, 26]),
    (5, 134, 26, 1, 108, 0, 0, [6, 30]),
    (6, 172, 18, 2, 68, 0, 0, [6, 34]),
    (7, 196, 20, 2, 78, 0, 0, [6, 22, 38]),
    (8, 242, 24, 2, 97, 0, 0, [6, 24, 42]),
    (9, 292, 30, 2, 116, 0, 0, [6, 26, 46]),
    (10, 346, 18, 2, 68, 2, 69, [6, 28, 50]),
]

# ECC Level L format info strings (masks 0..7), pre-computed BCH + mask 0x5412
_FORMAT_INFO_L = [
    0x77C4,
    0x72F3,
    0x7DAA,
    0x789D,
    0x662F,
    0x6318,
    0x6C41,
    0x6976,
]

_VERSION_INFO = {
    7: 0x07C94,
    8: 0x085BC,
    9: 0x09A99,
    10: 0x0A4D3,
}


def _select_version(payload_len: int):
    for spec in _VERSION_SPECS:
        ver, _, _, g1_b, g1_d, g2_b, g2_d, _ = spec
        data_cw = g1_b * g1_d + g2_b * g2_d
        char_count_bits = 8 if ver <= 9 else 16
        # 4 bits mode + char_count_bits + payload_bytes*8 <= data_cw*8
        max_bytes = (data_cw * 8 - 4 - char_count_bits) // 8
        if payload_len <= max_bytes:
            return spec
    raise ValueError('QR payload exceeds supported length.')


def _build_codewords(payload: bytes, spec) -> list[int]:
    ver, _, ec_per_block, g1_b, g1_d, g2_b, g2_d, _ = spec
    data_cw = g1_b * g1_d + g2_b * g2_d

    bits: list[int] = []

    def push_bits(val: int, length: int):
        for shift in range(length - 1, -1, -1):
            bits.append((val >> shift) & 1)

    push_bits(0b0100, 4)  # Byte mode
    push_bits(len(payload), 8 if ver <= 9 else 16)
    for byte in payload:
        push_bits(byte, 8)

    # Terminator
    rem = data_cw * 8 - len(bits)
    push_bits(0, min(4, rem))
    while len(bits) % 8 != 0:
        bits.append(0)

    data_bytes: list[int] = []
    for i in range(0, len(bits), 8):
        val = 0
        for b in bits[i : i + 8]:
            val = (val << 1) | b
        data_bytes.append(val)

    pad_cycle = (0xEC, 0x11)
    idx = 0
    while len(data_bytes) < data_cw:
        data_bytes.append(pad_cycle[idx % 2])
        idx += 1

    blocks: list[list[int]] = []
    ec_blocks: list[list[int]] = []
    offset = 0
    for count, block_len in ((g1_b, g1_d), (g2_b, g2_d)):
        for _ in range(count):
            blk = data_bytes[offset : offset + block_len]
            offset += block_len
            blocks.append(blk)
            ec_blocks.append(_rs_remainder(blk, ec_per_block))

    interleaved: list[int] = []
    max_data_len = max(len(b) for b in blocks)
    for col in range(max_data_len):
        for blk in blocks:
            if col < len(blk):
                interleaved.append(blk[col])
    for col in range(ec_per_block):
        for ec in ec_blocks:
            interleaved.append(ec[col])
    return interleaved


def _place_finder(grid: list[list[int | None]], row: int, col: int) -> None:
    size = len(grid)
    for r in range(-1, 8):
        for c in range(-1, 8):
            rr, cc = row + r, col + c
            if 0 <= rr < size and 0 <= cc < size:
                if 0 <= r <= 6 and 0 <= c <= 6:
                    is_dark = (
                        r in (0, 6)
                        or c in (0, 6)
                        or (2 <= r <= 4 and 2 <= c <= 4)
                    )
                    grid[rr][cc] = 1 if is_dark else 0
                else:
                    grid[rr][cc] = 0


def _place_alignment(grid: list[list[int | None]], row: int, col: int) -> None:
    for r in range(-2, 3):
        for c in range(-2, 3):
            is_dark = abs(r) == 2 or abs(c) == 2 or (r == 0 and c == 0)
            grid[row + r][col + c] = 1 if is_dark else 0


def _encode_qr_matrix(text: str) -> list[list[int]]:
    payload = text.encode('utf-8')
    spec = _select_version(len(payload))
    ver, _, _, _, _, _, _, align = spec
    size = 17 + 4 * ver

    grid: list[list[int | None]] = [[None] * size for _ in range(size)]
    is_func = [[False] * size for _ in range(size)]

    def mark_func():
        for r in range(size):
            for c in range(size):
                if grid[r][c] is not None:
                    is_func[r][c] = True

    _place_finder(grid, 0, 0)
    _place_finder(grid, 0, size - 7)
    _place_finder(grid, size - 7, 0)

    # Alignment patterns
    for r in align:
        for c in align:
            if grid[r][c] is None:
                _place_alignment(grid, r, c)

    # Timing patterns
    for i in range(8, size - 8):
        bit = 1 if i % 2 == 0 else 0
        if grid[6][i] is None:
            grid[6][i] = bit
        if grid[i][6] is None:
            grid[i][6] = bit

    # Dark module & reserved format/version areas
    grid[size - 8][8] = 1
    mark_func()

    for i in range(9):
        if i != 6:
            is_func[8][i] = True
            is_func[i][8] = True
    for i in range(size - 8, size):
        is_func[8][i] = True
        is_func[i][8] = True

    if ver >= 7:
        v_bits = _VERSION_INFO[ver]
        for i in range(18):
            bit = (v_bits >> i) & 1
            r, c = i // 3, size - 11 + (i % 3)
            grid[r][c] = bit
            grid[c][r] = bit
            is_func[r][c] = True
            is_func[c][r] = True

    codewords = _build_codewords(payload, spec)
    bit_stream: list[int] = []
    for cw in codewords:
        for shift in range(7, -1, -1):
            bit_stream.append((cw >> shift) & 1)

    # Fill data bits zigzag
    bit_idx = 0
    col = size - 1
    upward = True
    while col > 0:
        if col == 6:
            col -= 1
        row_range = range(size - 1, -1, -1) if upward else range(size)
        for row in row_range:
            for dc in (0, -1):
                cc = col + dc
                if not is_func[row][cc]:
                    grid[row][cc] = bit_stream[bit_idx] if bit_idx < len(bit_stream) else 0
                    bit_idx += 1
        upward = not upward
        col -= 2

    # Evaluate masks 0..7 and choose lowest penalty
    best_matrix: list[list[int]] | None = None
    best_penalty = float('inf')

    for mask in range(8):
        masked = [[0] * size for _ in range(size)]
        for r in range(size):
            for c in range(size):
                val = int(grid[r][c] or 0)
                if not is_func[r][c]:
                    if (
                        (mask == 0 and (r + c) % 2 == 0)
                        or (mask == 1 and r % 2 == 0)
                        or (mask == 2 and c % 3 == 0)
                        or (mask == 3 and (r + c) % 3 == 0)
                        or (mask == 4 and (r // 2 + c // 3) % 2 == 0)
                        or (mask == 5 and (r * c) % 2 + (r * c) % 3 == 0)
                        or (mask == 6 and ((r * c) % 2 + (r * c) % 3) % 2 == 0)
                        or (mask == 7 and ((r + c) % 2 + (r * c) % 3) % 2 == 0)
                    ):
                        val ^= 1
                masked[r][c] = val

        # Place format info (ISO-18004: bit 14 is MSB at (8,0)/(size-1,8), bit 0 is LSB at (8,size-1)/(0,8))
        fmt = _FORMAT_INFO_L[mask]
        for i in range(15):
            bit = (fmt >> i) & 1
            # Copy 1: top-left around finder
            if i < 6:
                masked[i][8] = bit
            elif i < 8:
                masked[i + 1][8] = bit
            elif i == 8:
                masked[8][7] = bit
            else:
                masked[8][14 - i] = bit

            # Copy 2: bottom-left & top-right
            if i < 8:
                masked[8][size - 1 - i] = bit
            else:
                masked[size - 15 + i][8] = bit

        penalty = _calc_penalty(masked)
        if penalty < best_penalty:
            best_penalty = penalty
            best_matrix = masked

    assert best_matrix is not None
    return best_matrix


def _calc_penalty(m: list[list[int]]) -> int:
    size = len(m)
    penalty = 0

    for line in m:
        run = 1
        for i in range(1, size):
            if line[i] == line[i - 1]:
                run += 1
            else:
                if run >= 5:
                    penalty += 3 + (run - 5)
                run = 1
        if run >= 5:
            penalty += 3 + (run - 5)

    for c in range(size):
        run = 1
        for r in range(1, size):
            if m[r][c] == m[r - 1][c]:
                run += 1
            else:
                if run >= 5:
                    penalty += 3 + (run - 5)
                run = 1
        if run >= 5:
            penalty += 3 + (run - 5)

    for r in range(size - 1):
        for c in range(size - 1):
            if m[r][c] == m[r][c + 1] == m[r + 1][c] == m[r + 1][c + 1]:
                penalty += 3

    dark = sum(sum(row) for row in m)
    total = size * size
    pct = (dark * 100) // total
    penalty += (min(abs(pct - 50) // 5, 10)) * 10
    return penalty


def generate_qr_svg(data: str, module_size: int = 8, quiet_zone: int = 4) -> str:
    """Render an inline SVG QR code string for the given payload."""
    matrix = _encode_qr_matrix(data)
    size = len(matrix)
    total = (size + quiet_zone * 2) * module_size

    paths = []
    for r, row in enumerate(matrix):
        for c, cell in enumerate(row):
            if cell:
                x = (c + quiet_zone) * module_size
                y = (r + quiet_zone) * module_size
                paths.append(f'M{x} {y}h{module_size}v{module_size}h-{module_size}z')

    d_attr = ''.join(paths)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {total}" '
        f'width="{total}" height="{total}" role="img" aria-label="{escape("Session QR Code")}">'
        f'<rect width="100%" height="100%" fill="#ffffff"/>'
        f'<path d="{d_attr}" fill="#1e1b4b"/>'
        f'</svg>'
    )
