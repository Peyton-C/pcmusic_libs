// Renders a MIDI file through Apple's DLS synth to a float WAV, offline and faster than
// real time. From the Housewife scripts' midi2wav.swift, with the rate, the tail, the
// sound bank and float output as arguments. pcmusic.render builds and runs it.
//
// Usage: midi2wav input.mid output.wav rate tail [bank.dls]
import Foundation
import AudioToolbox
import AVFoundation

let args = CommandLine.arguments
guard args.count == 5 || args.count == 6, let sampleRate = Double(args[3]), let tail = Double(args[4]) else {
    fputs("Usage: midi2wav input.mid output.wav rate tail [bank.dls]\n", stderr)
    exit(2)
}
let midiURL = URL(fileURLWithPath: args[1])
let outURL = URL(fileURLWithPath: args[2])
let bankPath = args.count == 6 ? args[5]
    : "/System/Library/Components/CoreAudio.component/Contents/Resources/gs_instruments.dls"

func check(_ status: OSStatus, _ msg: String) {
    if status != noErr {
        fputs("Error \(status) at \(msg)\n", stderr)
        exit(1)
    }
}

var seq: MusicSequence?
check(NewMusicSequence(&seq), "NewMusicSequence")
check(MusicSequenceFileLoad(seq!, midiURL as CFURL, .midiType, MusicSequenceLoadFlags()), "MusicSequenceFileLoad")

var trackCount: UInt32 = 0
check(MusicSequenceGetTrackCount(seq!, &trackCount), "GetTrackCount")
var maxBeats: MusicTimeStamp = 0
for i in 0..<trackCount {
    var trk: MusicTrack?
    check(MusicSequenceGetIndTrack(seq!, i, &trk), "GetIndTrack")
    var len: MusicTimeStamp = 0
    var sz = UInt32(MemoryLayout<MusicTimeStamp>.size)
    check(MusicTrackGetProperty(trk!, kSequenceTrackProperty_TrackLength, &len, &sz), "GetTrackLength")
    if len > maxBeats { maxBeats = len }
}
var totalSec: Float64 = 0
check(MusicSequenceGetSecondsForBeats(seq!, maxBeats, &totalSec), "GetSecondsForBeats")
totalSec += tail

var graph: AUGraph?
check(NewAUGraph(&graph), "NewAUGraph")
var synthDesc = AudioComponentDescription(
    componentType: kAudioUnitType_MusicDevice, componentSubType: kAudioUnitSubType_DLSSynth,
    componentManufacturer: kAudioUnitManufacturer_Apple, componentFlags: 0, componentFlagsMask: 0)
var outDesc = AudioComponentDescription(
    componentType: kAudioUnitType_Output, componentSubType: kAudioUnitSubType_GenericOutput,
    componentManufacturer: kAudioUnitManufacturer_Apple, componentFlags: 0, componentFlagsMask: 0)
var synthNode: AUNode = 0
var outNode: AUNode = 0
check(AUGraphAddNode(graph!, &synthDesc, &synthNode), "AddNode synth")
check(AUGraphAddNode(graph!, &outDesc, &outNode), "AddNode out")
check(AUGraphOpen(graph!), "AUGraphOpen")
check(AUGraphConnectNodeInput(graph!, synthNode, 0, outNode, 0), "Connect")

var synthUnit: AudioUnit?
var outUnit: AudioUnit?
check(AUGraphNodeInfo(graph!, synthNode, nil, &synthUnit), "NodeInfo synth")
check(AUGraphNodeInfo(graph!, outNode, nil, &outUnit), "NodeInfo out")

let bankURL = URL(fileURLWithPath: bankPath)
var bankCFURL: Unmanaged<CFURL>? = Unmanaged.passUnretained(bankURL as CFURL)
check(AudioUnitSetProperty(synthUnit!, kMusicDeviceProperty_SoundBankURL, kAudioUnitScope_Global, 0, &bankCFURL,
                           UInt32(MemoryLayout<Unmanaged<CFURL>?>.size)), "SetSoundBankURL")

var asbd = AudioStreamBasicDescription(
    mSampleRate: sampleRate, mFormatID: kAudioFormatLinearPCM,
    mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagIsNonInterleaved,
    mBytesPerPacket: 4, mFramesPerPacket: 1, mBytesPerFrame: 4,
    mChannelsPerFrame: 2, mBitsPerChannel: 32, mReserved: 0)
let asbdSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
check(AudioUnitSetProperty(synthUnit!, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 0, &asbd, asbdSize), "SetFormat synth")
check(AudioUnitSetProperty(outUnit!, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &asbd, asbdSize), "SetFormat out in")
check(AudioUnitSetProperty(outUnit!, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 0, &asbd, asbdSize), "SetFormat out out")

var maxFrames: UInt32 = 4096
check(AudioUnitSetProperty(synthUnit!, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &maxFrames, 4), "MaxFrames synth")
check(AudioUnitSetProperty(outUnit!, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &maxFrames, 4), "MaxFrames out")
var offline: UInt32 = 1
check(AudioUnitSetProperty(synthUnit!, kAudioUnitProperty_OfflineRender, kAudioUnitScope_Global, 0, &offline, 4), "OfflineRender synth")

check(AUGraphInitialize(graph!), "AUGraphInitialize")
check(MusicSequenceSetAUGraph(seq!, graph!), "SetAUGraph")

var player: MusicPlayer?
check(NewMusicPlayer(&player), "NewMusicPlayer")
check(MusicPlayerSetSequence(player!, seq!), "SetSequence")
check(MusicPlayerPreroll(player!), "Preroll")
check(MusicPlayerStart(player!), "Start")

let procFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: 2, interleaved: false)!
// Float out, where the Housewife renderer wrote 16-bit: pcmusic reads float everywhere
let fileSettings: [String: Any] = [
    AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: sampleRate, AVNumberOfChannelsKey: 2,
    AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsBigEndianKey: false,
    AVLinearPCMIsNonInterleaved: false]
let audioFile: AVAudioFile
do {
    audioFile = try AVAudioFile(forWriting: outURL, settings: fileSettings, commonFormat: .pcmFormatFloat32, interleaved: false)
} catch {
    fputs("Error opening \(outURL.path): \(error)\n", stderr)
    exit(1)
}

let totalFrames = Int(ceil(totalSec * sampleRate))
let chunkFrames: UInt32 = 512
var currentFrame = 0
var timeStamp = AudioTimeStamp()
timeStamp.mFlags = .sampleTimeValid
while currentFrame < totalFrames {
    let n = min(chunkFrames, UInt32(totalFrames - currentFrame))
    let buf = AVAudioPCMBuffer(pcmFormat: procFormat, frameCapacity: n)!
    buf.frameLength = n
    timeStamp.mSampleTime = Float64(currentFrame)
    var flags = AudioUnitRenderActionFlags()
    check(AudioUnitRender(outUnit!, &flags, &timeStamp, 0, n, buf.mutableAudioBufferList), "AudioUnitRender")
    do { try audioFile.write(from: buf) } catch {
        fputs("Error writing: \(error)\n", stderr)
        exit(1)
    }
    currentFrame += Int(n)
}

MusicPlayerStop(player!)
DisposeMusicPlayer(player!)
DisposeAUGraph(graph!)
DisposeMusicSequence(seq!)
