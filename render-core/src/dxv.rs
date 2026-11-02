//! Resolume DXV3 DXT1 frames → raw BC1 blocks.
//!
//! Ported from FFmpeg's `libavcodec/dxv.c` (`dxv_decode`'s header,
//! `dxv_decompress_dxt1` and the `CHECKPOINT` macro), so this one file stays
//! under FFmpeg's licence:
//!
//! Copyright (C) 2015 Vittorio Giovara <vittorio.giovara@gmail.com>
//! Copyright (C) 2018 Paul B Mahol
//!
//! This library is free software; you can redistribute it and/or modify it
//! under the terms of the GNU Lesser General Public License as published by
//! the Free Software Foundation; either version 2.1 of the License, or (at
//! your option) any later version.
//!
//! This library is distributed in the hope that it will be useful, but
//! WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
//! or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public
//! License for more details.
//!
//! You should have received a copy of the GNU Lesser General Public License
//! along with this library; if not, write to the Free Software Foundation,
//! Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
//!
//! Only DXT1 is here: the other variants (`DXT5`, `YCG6`, `YG10`, old headers)
//! fail by name and import converts them.
//!
//! **Layout.** A frame doesn't state its size. Its texture is always
//! `ceil16(w) × ceil16(h)`, whatever the visible size (every frame scanned in
//! 1,003 Resolume files, and FFmpeg ≥ 8.0's encoder), so the caller passes the
//! visible size and crops at upload. ffmpeg ≤ 7.x wrote another layout: those
//! files don't play.

use anyhow::{bail, Result};

const HEADER_BYTES: usize = 12;
const VERSION: u8 = 4;
/// Bytes per BC1 block.
const BLOCK_BYTES: u32 = 8;

/// Round up to a multiple of 16.
fn ceil16(v: u32) -> u32 {
    v.div_ceil(16) * 16
}

/// Blocks per row of the texture a `width`-wide frame stores.
pub fn blocks_wide(width: u32) -> u32 {
    ceil16(width) / 4
}

/// Block rows of the texture a `height`-tall frame stores.
pub fn blocks_high(height: u32) -> u32 {
    ceil16(height) / 4
}

/// Bytes per stored block row.
pub fn row_bytes(width: u32) -> u32 {
    blocks_wide(width) * BLOCK_BYTES
}

/// Unpack one frame into raw BC1 blocks (`out` is resized to fit, which is
/// free when the previous frame had the same size). Errors never panic: a
/// corrupt frame is a skipped frame.
pub fn decode_frame(frame: &[u8], width: u32, height: u32, out: &mut Vec<u8>) -> Result<()> {
    let (raw, payload) = parse_header(frame)?;
    let bytes = (row_bytes(width) * blocks_high(height)) as usize;
    if raw {
        // The encoder stores a frame as it is when packing doesn't help. Per
        // frame: real clips mix the two.
        let Some(blocks) = payload.get(..bytes) else {
            bail!("raw DXV frame has {} bytes, expected {bytes}", payload.len());
        };
        out.clear();
        out.extend_from_slice(blocks);
        return Ok(());
    }
    out.resize(bytes, 0);
    unpack(payload, out)
}

/// The 12-byte header: `(raw blocks?, payload)`.
fn parse_header(frame: &[u8]) -> Result<(bool, &[u8])> {
    let Some(header) = frame.get(..HEADER_BYTES) else {
        bail!("truncated DXV header ({} bytes)", frame.len());
    };
    // A little-endian fourcc: the bytes on disk read backwards.
    match &header[..4] {
        b"1TXD" => {}
        b"5TXD" | b"6GCY" | b"01GY" => {
            let name: String = header[..4].iter().rev().map(|&b| b as char).collect();
            bail!("DXV variant {name} isn't supported (the engine plays DXV DXT1; Make playable converts it)");
        }
        _ => bail!("old-format or unknown DXV frame (the engine plays DXV3 DXT1; Make playable converts it)"),
    }
    if header[4] != VERSION {
        bail!("DXV version byte {} isn't supported (expected {VERSION})", header[4]);
    }
    let raw = header[6] != 0;
    let size = u32::from_le_bytes([header[8], header[9], header[10], header[11]]) as usize;
    let payload = &frame[HEADER_BYTES..];
    if size != payload.len() {
        bail!("DXV header says {size} payload bytes, the frame has {}", payload.len());
    }
    Ok((raw, payload))
}

/// The input side of the packed stream: little-endian reads plus the 2-bit
/// opcodes, sixteen to a control word.
struct Input<'a> {
    data: &'a [u8],
    at: usize,
    control: u32,
    opcodes_left: u32,
}

impl Input<'_> {
    #[inline]
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        match self.data.get(self.at..self.at + N) {
            Some(b) => {
                self.at += N;
                Ok(b.try_into().expect("slice of N bytes"))
            }
            None => bail!("DXV frame ends early, at input byte {}", self.at),
        }
    }

    /// The next opcode as a copy distance in words, for a copy at word `pos`;
    /// 0 = literal.
    #[inline]
    fn distance(&mut self, pos: usize) -> Result<usize> {
        if self.opcodes_left == 0 {
            self.control = u32::from_le_bytes(self.take()?);
            self.opcodes_left = 16;
        }
        let op = self.control & 3;
        self.control >>= 2;
        self.opcodes_left -= 1;
        let distance = match op {
            0 => return Ok(0),
            1 => 2,
            2 => (self.take::<1>()?[0] as usize + 2) * 2,
            _ => (u16::from_le_bytes(self.take()?) as usize + 0x102) * 2,
        };
        if distance > pos {
            bail!("DXV copy distance {distance} reaches before the start (word {pos})");
        }
        Ok(distance)
    }
}

#[inline]
fn copy_word(out: &mut [u8], pos: usize, distance: usize) {
    let (from, to) = ((pos - distance) * 4, pos * 4);
    out.copy_within(from..from + 4, to);
}

/// Fill `out` (a whole number of blocks, so an even number of words). Stops
/// when it is full, ignoring what's left: no real frame ends cleanly on its
/// last opcode.
fn unpack(payload: &[u8], out: &mut [u8]) -> Result<()> {
    let mut input = Input { data: payload, at: 0, control: 0, opcodes_left: 0 };
    let words = out.len() / 4;
    if words < 2 {
        bail!("empty DXV texture");
    }
    out[..8].copy_from_slice(&input.take::<8>()?);
    let mut pos = 2;
    while pos + 2 <= words {
        let distance = input.distance(pos)?;
        if distance != 0 {
            copy_word(out, pos, distance);
            copy_word(out, pos + 1, distance);
            pos += 2;
            continue;
        }
        // Opcode 0 is followed by one opcode per word.
        for _ in 0..2 {
            let distance = input.distance(pos)?;
            if distance != 0 {
                copy_word(out, pos, distance);
            } else {
                out[pos * 4..pos * 4 + 4].copy_from_slice(&input.take::<4>()?);
            }
            pos += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet(raw: bool, payload: &[u8]) -> Vec<u8> {
        let mut p = b"1TXD".to_vec();
        p.extend([VERSION, 0, raw as u8, 0]);
        p.extend((payload.len() as u32).to_le_bytes());
        p.extend(payload);
        p
    }

    /// One opcode and the input bytes it consumes.
    type Op = (u32, Vec<u8>);

    fn literal(v: u32) -> Op {
        (0, v.to_le_bytes().to_vec())
    }

    /// A packed stream: the first two words, then opcodes sixteen to a control
    /// word, each control word followed by what its opcodes read.
    fn stream(ops: &[Op]) -> Vec<u8> {
        let mut p = [1u32.to_le_bytes(), 2u32.to_le_bytes()].concat();
        for chunk in ops.chunks(16) {
            let control = chunk.iter().enumerate().fold(0u32, |v, (i, (op, _))| v | op << (2 * i));
            p.extend(control.to_le_bytes());
            p.extend(chunk.iter().flat_map(|(_, data)| data.iter().copied()));
        }
        p
    }

    /// `n` copies of the previous two words.
    fn repeat_pairs(n: usize) -> Vec<Op> {
        vec![(1, vec![]); n]
    }

    fn words(payload: &[u8], w: u32, h: u32) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        decode_frame(&packet(false, payload), w, h, &mut out)?;
        Ok(out.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// 16×16 is 4 × 4 blocks: 32 words, so 15 pairs after the first two words.
    fn words_16(payload: &[u8]) -> Result<Vec<u32>> {
        words(payload, 16, 16)
    }

    #[test]
    fn opcode_1_copies_the_previous_two_words() {
        let w = words_16(&stream(&repeat_pairs(15))).unwrap();
        assert_eq!(w.len(), 32);
        assert!(w.chunks(2).all(|c| c == [1, 2]));
    }

    #[test]
    fn opcode_0_reads_one_opcode_per_word() {
        let mut ops = vec![(0, vec![]), literal(3), (1, vec![])];
        ops.extend(repeat_pairs(14));
        let w = words_16(&stream(&ops)).unwrap();
        assert_eq!(&w[..6], &[1, 2, 3, 2, 3, 2]);
    }

    #[test]
    fn opcode_2_reads_a_byte_distance() {
        let mut ops = vec![(0, vec![]), literal(3), literal(4), (2, vec![0])]; // (0 + 2) * 2 = 4 back
        ops.extend(repeat_pairs(13));
        let w = words_16(&stream(&ops)).unwrap();
        assert_eq!(&w[..6], &[1, 2, 3, 4, 1, 2]);
    }

    #[test]
    fn opcode_3_reads_a_u16_distance() {
        // (0 + 0x102) * 2 = 516 words back, so 128×64 (1,024 words) with 257
        // literal pairs first.
        let mut ops = Vec::new();
        for i in 0..257 {
            ops.extend([(0, vec![]), literal(100 + i), literal(100 + i)]);
        }
        ops.push((3, vec![0, 0]));
        ops.extend(repeat_pairs(253));
        let w = words(&stream(&ops), 128, 64).unwrap();
        assert_eq!(w.len(), 1024);
        assert_eq!(&w[514..518], &[356, 356, 1, 2]);
    }

    #[test]
    fn leftover_input_is_ignored_once_the_output_is_full() {
        let mut p = stream(&repeat_pairs(15));
        p.extend([0u8; 9]);
        assert_eq!(words_16(&p).unwrap().len(), 32);
    }

    #[test]
    fn raw_frames_copy_blocks_and_a_short_one_fails() {
        let blocks: Vec<u8> = (0..128).collect();
        let mut out = Vec::new();
        decode_frame(&packet(true, &blocks), 16, 16, &mut out).unwrap();
        assert_eq!(out, blocks);
        assert!(decode_frame(&packet(true, &blocks[..127]), 16, 16, &mut out).is_err());
    }

    #[test]
    fn truncated_input_and_bad_distances_are_errors() {
        // Every prefix of a stream that needs all its bytes.
        let mut ops = vec![(0, vec![]), literal(3), literal(4), (2, vec![0])];
        ops.extend(repeat_pairs(13));
        let p = stream(&ops);
        assert!(words_16(&p).is_ok());
        for n in 0..p.len() {
            assert!(words_16(&p[..n]).is_err(), "prefix of {n} bytes");
        }
        // Distances past the start, at word 2.
        let err = words_16(&stream(&[(2, vec![9])])).unwrap_err();
        assert!(format!("{err}").contains("before the start"), "{err}");
        assert!(words_16(&stream(&[(3, vec![0, 0])])).is_err());
        // Inside a literal pair too.
        assert!(words_16(&stream(&[(0, vec![]), (2, vec![9])])).is_err());
    }

    #[test]
    fn bad_headers_fail_by_name() {
        let mut out = Vec::new();
        assert!(decode_frame(&[1, 2, 3], 16, 16, &mut out).is_err());
        let error = |edit: &dyn Fn(&mut Vec<u8>)| {
            let mut p = packet(false, &[0; 8]);
            edit(&mut p);
            format!("{}", decode_frame(&p, 16, 16, &mut Vec::new()).unwrap_err())
        };
        for (tag, name) in [(b"5TXD", "DXT5"), (b"6GCY", "YCG6"), (b"01GY", "YG10")] {
            let err = error(&|p| p[..4].copy_from_slice(tag));
            assert!(err.contains(name), "{err}");
        }
        assert!(error(&|p| p[..4].copy_from_slice(&[8, 0, 0, 0x21])).contains("old-format"));
        assert!(error(&|p| p[4] = 3).contains("version"));
        assert!(error(&|p| p[8] = 9).contains("payload"));
    }

    #[test]
    fn stored_rows_round_up_to_16() {
        assert_eq!((blocks_wide(1186), blocks_high(668)), (300, 168));
        assert_eq!((row_bytes(1920), blocks_high(1080)), (3840, 272));
        assert_eq!((blocks_wide(16), blocks_high(16)), (4, 4));
    }
}
