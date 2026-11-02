// Apple's frame interpolator as a pipe: RGBA8 frames in on stdin, `factor` times
// as many out on stdout. Built and run by wzrd/interpolate.py (macOS 15.4+).
//
//   vt_interpolate <width> <height> <factor>
//
// Exactly n × factor frames come out, so the clip keeps its duration at
// fps × factor: the last source frame's in-betweens lead back to the first frame
// (a loop stays seamless). A hard cut, including that seam on a clip that doesn't
// loop, holds the previous frame instead of morphing across it.
//
// Pixels go straight into half-float buffers with no colour management: Core Image
// would convert tagged clips and shift their brightness.

import Accelerate
import CoreMedia
import CoreVideo
import Foundation
import VideoToolbox

func die(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

/// Mean RGB difference on a sparse grid, 0–255: enough to tell a cut from motion.
func difference(_ a: [UInt8], _ b: [UInt8], width: Int, height: Int) -> Double {
    var total = 0
    var count = 0
    for y in stride(from: 0, to: height, by: 8) {
        for x in stride(from: 0, to: width, by: 8) {
            let i = (y * width + x) * 4
            total += abs(Int(a[i]) - Int(b[i])) + abs(Int(a[i + 1]) - Int(b[i + 1])) + abs(Int(a[i + 2]) - Int(b[i + 2]))
            count += 3
        }
    }
    return Double(total) / Double(max(count, 1))
}

/// A jump well past this clip's usual frame-to-frame change.
struct CutDetector {
    private var recent: [Double] = []

    mutating func isCut(_ d: Double) -> Bool {
        let median = recent.isEmpty ? 0 : recent.sorted()[recent.count / 2]
        let cut = d > (recent.count < 3 ? 60 : max(30, 4 * median))
        if !cut {
            recent.append(d)
            if recent.count > 9 { recent.removeFirst() }
        }
        return cut
    }
}

@available(macOS 15.4, *)
func run(width: Int, height: Int, factor: Int) async throws {
    guard VTFrameRateConversionConfiguration.isSupported else { die("frame interpolation isn't supported on this Mac") }
    guard let config = VTFrameRateConversionConfiguration(
        frameWidth: width, frameHeight: height, usePrecomputedFlow: false,
        qualityPrioritization: .normal, revision: .revision1)
    else { die("no frame interpolation for \(width)x\(height)") }
    let processor = VTFrameProcessor()
    try processor.startSession(configuration: config)
    defer { processor.endSession() }

    func pool(_ attributes: [String: Any]) -> CVPixelBufferPool {
        var p: CVPixelBufferPool?
        guard CVPixelBufferPoolCreate(nil, nil, attributes as CFDictionary, &p) == kCVReturnSuccess, let p else {
            die("can't allocate frame buffers")
        }
        return p
    }
    let sourcePool = pool(config.sourcePixelBufferAttributes)
    let destinationPool = pool(config.destinationPixelBufferAttributes)
    func buffer(_ p: CVPixelBufferPool) -> CVPixelBuffer {
        var b: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, p, &b) == kCVReturnSuccess, let b else { die("out of frame buffers") }
        return b
    }

    let frameBytes = width * height * 4
    func readFrame() -> [UInt8]? {
        var frame = [UInt8](repeating: 0, count: frameBytes)
        return fread(&frame, 1, frameBytes, stdin) == frameBytes ? frame : nil
    }
    func writeFrame(_ frame: [UInt8]) {
        if fwrite(frame, 1, frameBytes, stdout) != frameBytes { die("the encoder stopped reading") }
    }
    func upload(_ frame: [UInt8]) -> CVPixelBuffer {
        let target = buffer(sourcePool)
        CVPixelBufferLockBaseAddress(target, [])
        defer { CVPixelBufferUnlockBaseAddress(target, []) }
        frame.withUnsafeBytes { raw in
            var from = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: raw.baseAddress!), height: vImagePixelCount(height),
                width: vImagePixelCount(width * 4), rowBytes: width * 4)
            var to = vImage_Buffer(
                data: CVPixelBufferGetBaseAddress(target)!, height: vImagePixelCount(height),
                width: vImagePixelCount(width * 4), rowBytes: CVPixelBufferGetBytesPerRow(target))
            vImageConvert_Planar8toPlanar16F(&from, &to, 0)
        }
        return target
    }
    func download(_ source: CVPixelBuffer) -> [UInt8] {
        var frame = [UInt8](repeating: 0, count: frameBytes)
        CVPixelBufferLockBaseAddress(source, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(source, .readOnly) }
        frame.withUnsafeMutableBytes { raw in
            var from = vImage_Buffer(
                data: CVPixelBufferGetBaseAddress(source)!, height: vImagePixelCount(height),
                width: vImagePixelCount(width * 4), rowBytes: CVPixelBufferGetBytesPerRow(source))
            var to = vImage_Buffer(
                data: raw.baseAddress!, height: vImagePixelCount(height),
                width: vImagePixelCount(width * 4), rowBytes: width * 4)
            vImageConvert_Planar16FtoPlanar8(&from, &to, 0)
        }
        return frame
    }

    let phases = (1..<factor).map { Float($0) / Float(factor) }
    let tick: CMTimeValue = 1000
    let timescale: CMTimeScale = 30000
    var index: CMTimeValue = 0
    var sequential = false

    /// Write `a` and what goes between it and `b` (`b` is written by the next pair).
    func pair(_ a: [UInt8], _ aBuffer: CVPixelBuffer, _ b: [UInt8], _ bBuffer: CVPixelBuffer, cut: Bool) async throws {
        writeFrame(a)
        if cut {
            for _ in phases { writeFrame(a) }
            sequential = false
            index += 1
            return
        }
        let start = index * tick
        let destinations = phases.map { phase in
            VTFrameProcessorFrame(
                buffer: buffer(destinationPool),
                presentationTimeStamp: CMTime(value: start + CMTimeValue(Float(tick) * phase), timescale: timescale))!
        }
        let parameters = VTFrameRateConversionParameters(
            sourceFrame: VTFrameProcessorFrame(buffer: aBuffer, presentationTimeStamp: CMTime(value: start, timescale: timescale))!,
            nextFrame: VTFrameProcessorFrame(buffer: bBuffer, presentationTimeStamp: CMTime(value: start + tick, timescale: timescale))!,
            opticalFlow: nil, interpolationPhase: phases,
            submissionMode: sequential ? .sequential : .random, destinationFrames: destinations)!
        try await processor.process(parameters: parameters)
        for destination in destinations { writeFrame(download(destination.buffer)) }
        sequential = true
        index += 1
    }

    guard let first = readFrame() else { die("no frames on stdin") }
    let firstBuffer = upload(first)
    var cuts = CutDetector()
    var previous = first
    var previousBuffer = firstBuffer
    while let next = readFrame() {
        let nextBuffer = upload(next)
        let cut = cuts.isCut(difference(previous, next, width: width, height: height))
        try await pair(previous, previousBuffer, next, nextBuffer, cut: cut)
        previous = next
        previousBuffer = nextBuffer
    }
    // Back to the first frame: not a continuation of the sequence just processed.
    sequential = false
    let seamIsCut = index == 0 || cuts.isCut(difference(previous, first, width: width, height: height))
    try await pair(previous, previousBuffer, first, firstBuffer, cut: seamIsCut)
    fflush(stdout)
}

let arguments = CommandLine.arguments
guard arguments.count == 4, let width = Int(arguments[1]), let height = Int(arguments[2]), let factor = Int(arguments[3]),
    width > 0, height > 0, factor >= 2
else { die("usage: vt_interpolate <width> <height> <factor>") }

guard #available(macOS 15.4, *) else { die("frame interpolation needs macOS 15.4 or newer") }
let finished = DispatchSemaphore(value: 0)
Task {
    do {
        try await run(width: width, height: height, factor: factor)
    } catch {
        die("frame interpolation failed: \(error)")
    }
    finished.signal()
}
finished.wait()
