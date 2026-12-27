(*
neuralaudio
Copyright (C) 2026 Joao Paulo Schwarz Schuler

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program; if not, write to the Free Software
Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
*)

// AUDIO FRONTEND for speech models - the first audio unit in the library.
//
// Two building blocks, both consumed by the Whisper import target
// (neural/neuralpretrained.pas BuildWhisperFromSafeTensors and the
// examples/WhisperTranscribe demo):
//
//   - LoadWav16ToVolume: a minimal RIFF/WAVE reader for 16-bit PCM files
//     (mono or multi-channel - channels are averaged to mono). Returns the
//     sample rate; samples land in [-1, 1) floats, the torchaudio/soundfile
//     convention (s / 32768).
//
//   - ComputeWhisperLogMel: the EXACT log-mel spectrogram of HF transformers'
//     WhisperFeatureExtractor (verified to ~1e-5 against the float64 oracle in
//     tests/fixtures/whisper_mel_oracle.json):
//       * pad/truncate the waveform to NumFrames*160 samples (30 s = 480000
//         at the canonical NumFrames = 3000),
//       * center-REFLECT-pad by n_fft/2 = 200 samples on both sides,
//       * 400-point STFT (PERIODIC hann window, hop 160) - computed here as a
//         two-factor (20 x 20) real DFT against precomputed cos/sin tables
//         (RealFramePowerSpectrum); all-zero frames (the 30 s padding tail)
//         are skipped,
//       * power spectrum (201 bins) through the SLANEY-scale, slaney-NORMED
//         80-filter triangular mel bank (mel_filter_bank(num_frequency_bins=
//         201, num_mel_filters=80, min=0, max=8000, norm="slaney",
//         mel_scale="slaney")),
//       * log10 floored at 1e-10, the LAST frame dropped (3001 -> 3000),
//       * global max-minus-8 clamp, then (x + 4) / 4.
//     Output volume layout: (NumFrames, 1, NumMelBins) - the time axis along
//     SizeX, mel bins along Depth, matching the (SeqLen, 1, Channels)
//     convention of every sequence layer and the Whisper encoder input.
//     Everything is computed in double precision; only the final write into
//     the volume rounds to float32.
//
// Coded by Claude (AI).
unit neuralaudio;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}

interface

uses
  Classes, SysUtils, Math, neuralvolume, pascoremath32;

// Reads a 16-bit PCM RIFF/WAVE file into Samples as mono floats in [-1, 1)
// (multi-channel input is averaged). Samples is resized to (N, 1, 1).
// Returns the sample rate in Hz. Raises Exception on anything that is not
// an uncompressed 16-bit PCM WAV.
function LoadWav16ToVolume(const FileName: string;
  Samples: TNNetVolume): integer;

// Writes Samples (a mono waveform, floats in [-1, 1], laid out along FData as
// LoadWav16ToVolume reads them) to a canonical mono 16-bit PCM RIFF/WAVE file.
// Samples are clamped to [-1, 1] and scaled to int16 (x * 32768, rounded and
// clamped to the int16 range). This is the inverse of LoadWav16ToVolume
// (which divides by 32768) to within 1 LSB.
procedure SaveVolumeToWav16(Samples: TNNetVolume; const FileName: string;
  SampleRate: integer = 16000);

// Writes the 44-byte header of a 16-bit PCM RIFF/WAVE file whose data chunk holds
// FrameCount frames of NumChannels interleaved samples; raises above 4 GiB of data.
procedure WriteWav16Header(Stream: TStream; NumChannels: word;
  SampleRate, FrameCount: longword);

// Reads the header of a 16-bit PCM RIFF/WAVE file (SourceName in messages) and leaves Stream
// at its first sample. FrameCount counts the frames present: a cut file has fewer. Else raises.
procedure ReadWav16Header(Stream: TStream; const SourceName: string;
  out NumChannels: word; out SampleRate, FrameCount: longword);

// Sample-rate conversion of a mono waveform (floats in [-1, 1], laid out
// along FData as LoadWav16ToVolume reads them) from SourceRate to TargetRate.
// Returns a NEWLY created TNNetVolume of shape (round(N * TargetRate /
// SourceRate), 1, 1) - the CALLER OWNS and must Free it.
//
// Quality: a windowed-sinc (Lanczos, default A = csResampleLanczosA lobes)
// polyphase-style kernel evaluated per output sample. For DOWNSAMPLING the
// sinc cutoff is lowered to the output Nyquist (cutoff = TargetRate /
// SourceRate in input-sample units), so the low-pass anti-alias filter is
// folded into the interpolation kernel - no separate pre-filter needed. For
// UPSAMPLING the cutoff stays at the input Nyquist (band-limited interp).
// This is materially better than naive linear interpolation for downsampling
// (linear leaves audible aliasing); the cost is O(N_out * 2*A/ratio) which is
// negligible next to the STFT/mel that follows.
//
// FAST PATH: when SourceRate = TargetRate the input is copied bit-identically
// (no kernel evaluated), so a 16 kHz -> 16 kHz call is a pure passthrough.
function ResampleVolume(Wave: TNNetVolume; SourceRate, TargetRate: integer): TNNetVolume;

// Convenience: ResampleVolume(Wave, SourceRate, 16000). Caller owns Result.
function ResampleVolumeTo16k(Wave: TNNetVolume; SourceRate: integer): TNNetVolume;

// Like LoadWav16ToVolume but the loaded waveform is resampled to TargetRate
// (default 16000 Hz) mono. When the file is already at TargetRate this is
// bit-identical to LoadWav16ToVolume. Returns TargetRate (always); Samples is
// the resampled mono waveform (N, 1, 1).
function LoadWavResampledToVolume(const FileName: string; Samples: TNNetVolume;
  TargetRate: integer = 16000): integer;

// Balanced two-factor split N = N1 * N2 with N1 as close to sqrt(N) as it can
// be. Returns False (and N1 = N, N2 = 1) when N is prime, i.e. when no useful
// Cooley-Tukey decomposition exists.
function SplitTwoFactors(N: integer; out N1, N2: integer): boolean;

// One-sided power spectrum |X[k]|^2 for k = 0..NumBins-1 of a real N-point
// frame, where X[k] = sum_n Frame[n] * (cos(2*pi*n*k/N) + i*sin(2*pi*n*k/N))
// - the codebase's forward STFT convention (stored Im = +sum x*sin; the sign
// is irrelevant to the power anyway).
//
// When N = N1 * N2 with N1, N2 > 1 this runs a two-factor Cooley-Tukey
// decomposition costing ~N*(N1+N2) butterflies instead of the direct
// N*NumBins, plus it evaluates only the k2 that land inside NumBins. Pass
// N1 = 0 (or a pair that does not multiply to N) to force the direct
// evaluation, which is also the correct path for a prime N.
//
// CosTab/SinTab must hold cos/sin(2*pi*j/N) for j = 0..N-1. ScrRe/ScrIm are
// caller-owned scratch of at least N doubles each: this routine allocates
// nothing because it runs once per STFT frame.
procedure RealFramePowerSpectrum(const Frame: array of double;
  N, NumBins, N1, N2: integer;
  const CosTab, SinTab: array of double;
  var ScrRe, ScrIm, PowerOut: array of double);

// HF WhisperFeatureExtractor log-mel spectrogram (see the unit header).
// Samples: mono waveform at 16 kHz, any length (padded/truncated to
// NumFrames*160 samples). Mel is resized to (NumFrames, 1, NumMelBins).
procedure ComputeWhisperLogMel(Samples: TNNetVolume; Mel: TNNetVolume;
  NumMelBins: integer = 80; NumFrames: integer = 3000);

// Convenience wrapper: load a WAV + ComputeWhisperLogMel. By default
// (Resample = True) a WAV at any sample rate is accepted and resampled to
// 16000 Hz mono via ResampleVolume (a 16 kHz file passes through untouched).
// Pass Resample = False to keep the strict v1 behaviour (raise Exception if
// the file is not already 16000 Hz).
procedure WhisperLogMelFromWavFile(const FileName: string; Mel: TNNetVolume;
  NumMelBins: integer = 80; NumFrames: integer = 3000;
  Resample: boolean = True);

// MusicGen Melody chroma front-end (HF transformers
// MusicgenMelodyFeatureExtractor): a 12-bin CHROMAGRAM of a reference waveform
// that conditions music generation in BuildMusicGenMelodyFromSafeTensors. The
// pipeline matches the feature extractor bit-for-bit:
//   - a POWER spectrogram (torchaudio.transforms.Spectrogram with
//     n_fft=NFFT, win_length=NFFT, hop_length=Hop, a PERIODIC Hann window,
//     center=True / reflect pad, NORMALIZED by the window L2 energy
//     sqrt(sum(window^2)), power=2);
//   - a chroma_filter_bank (librosa-style, see BuildChromaFilterBank) mapping
//     the NFFT div 2 + 1 one-sided FFT bins onto NumChroma pitch classes;
//   - per-frame inf-norm normalization (divide each chroma row by its max,
//     eps 1e-6);
//   - per-frame ARGMAX one-hot: the dominant pitch class is set to 1, the rest
//     to 0.
// Samples is a mono waveform at SampleRate (32000 for the real model; any
// length - padded to NFFT if shorter, matching the extractor). Chroma is
// resized to (NumFrames, 1, NumChroma): time along SizeX, pitch classes along
// Depth (the same (SeqLen,1,Channels) layout ComputeWhisperLogMel emits), where
// NumFrames = 1 + Samples.Size div Hop (the center-padded STFT frame count).
// Coded by Claude (AI).
procedure ComputeMusicgenMelodyChroma(Samples: TNNetVolume; Chroma: TNNetVolume;
  SampleRate: integer = 32000; NFFT: integer = 16384; Hop: integer = 4096;
  NumChroma: integer = 12);

// Builds the MusicGen Melody chroma filter bank (librosa/transformers
// chroma_filter_bank with tuning=0, power=2, weighting_parameters=(5,2),
// start_at_c_chroma=True): a (NumChroma x (NFFT div 2 + 1)) matrix projecting
// one-sided power-spectrum bins onto pitch classes. Filt is resized to
// (NumChroma, 1, NFFT div 2 + 1): Filt[c][b] is the weight of FFT bin b in
// chroma c. Depends only on (SampleRate, NFFT, NumChroma) - a fixed constant
// matrix for a given model. Coded by Claude (AI).
procedure BuildChromaFilterBank(Filt: TNNetVolume;
  SampleRate, NFFT, NumChroma: integer);

// Inverse STFT overlap-add (OLA) synthesis - the exact inverse of the forward
// real STFT used by ComputeWhisperLogMel (periodic Hann analysis window, same
// one-sided rDFT bin convention). Reconstructs a mono waveform from a complex
// spectrogram given as a magnitude + phase pair (ISTFTOverlapAdd) or as a
// real + imaginary pair (ISTFTOverlapAddReIm).
//
// Mag/Phase (or Re/Im) are (NumFrames, 1, NumFreqBins) volumes, time along
// SizeX and frequency bins along Depth - the same (SeqLen, 1, Channels) layout
// ComputeWhisperLogMel emits. NumFreqBins MUST equal NFFT div 2 + 1 (one-sided
// real-FFT layout). The bin convention mirrors the forward DFT tables exactly:
//   Re[k] = Mag[k]*cos(Phase[k]),  Im[k] = Mag[k]*sin(Phase[k])
// where the stored Im is +sum(x*sin(2*pi*k*t/NFFT)) (i.e. the negated standard
// imaginary part, identical to the forward CosTab/SinTab convention here), so
// a forward STFT computed with the file's tables fed straight back in is a true
// round-trip.
//
// Each frame is inverse-rDFT'd, multiplied by the synthesis Hann window, and
// overlap-added; the accumulated signal is then divided by the overlap-added
// squared-window envelope (the COLA / window_sumsquare normalization that
// torch/librosa apply), with a small epsilon guard against divide-by-zero at
// edge samples covered by no window. With a perfect-reconstruction Hann window
// and 75% overlap (HopLength = NFFT div 4) the interior reconstructs the
// original waveform to ~1e-12.
//
// Wave is resized to (NFFT + (NumFrames-1)*HopLength, 1, 1) - the full
// uncentred OLA length (NO librosa center-trim; trim NFFT div 2 from each end
// yourself if you fed a centre-padded forward STFT). The first and last
// ~NFFT-HopLength samples are partial-overlap (COLA not satisfied) and should
// be treated as edge transients.
procedure ISTFTOverlapAdd(Mag, Phase, Wave: TNNetVolume;
  NFFT: integer; HopLength: integer);

// As ISTFTOverlapAdd but the spectrogram is supplied as real + imaginary parts
// (same bin/sign convention as the forward CosTab/SinTab tables here) instead
// of magnitude + phase. ISTFTOverlapAdd is a thin wrapper over this.
procedure ISTFTOverlapAddReIm(Re, Im, Wave: TNNetVolume;
  NFFT: integer; HopLength: integer);

// torch.istft(Magnitude * exp(1j * Phase), NFFT, HopLength, center=True), periodic
// Hann: ISTFTOverlapAddReIm, then NFFT div 2 trimmed from both ends.
procedure ISTFTCenteredMagnitudePhase(Magnitude, Phase, Wave: TNNetVolume;
  NFFT: integer; HopLength: integer);

type
  // torch.stft defaults (center reflect pad, periodic Hann, onesided) and sign:
  // X[k] = sum w[n] x[n] exp(-2 pi i k n / NFFT); ISTFTOverlapAddReIm takes -Im.
  // Direct DFT for short NFFT, else TFFTPlan on two frames per complex FFT (UseFFT).
  // Outputs are (FrameCount, 1, BinCount), time along SizeX. Coded by Claude (AI).
  TNNetForwardSTFT = class(TObject)
  private
    FNFFT, FHopLength, FBinCount, FPadding: integer;
    FUseFFT: boolean;
    // Row Bin holds w[n]*cos(2 pi Bin n / NFFT) / -w[n]*sin(...), n = 0..NFFT-1.
    FWindowedCos, FWindowedNegSin: TNeuralFloatDynArr;
    FEdgeFrame: TNeuralFloatDynArr;
    // Two frames' bins: frame A at 0, frame B at BinCount.
    FBinRe, FBinIm: TNeuralFloatDynArr;
    FWindow, FFftRe, FFftIm: array of double;
    FFftPlan: TFFTPlan;
    // Lone (odd tail) frame: one real FFT instead of a pair.
    FRealFftPlan: TRealFFTPlan;
    procedure CheckWave(Wave: TNNetVolume);
    procedure SetUseFFT(Value: boolean);
    // Re/Im of frame FrameIdx of Wave into RePtr^/ImPtr^ (BinCount each), direct DFT.
    procedure ComputeFrameBins(Wave: TNNetVolume; FrameIdx: integer;
      RePtr, ImPtr: TNeuralFloatArrPtr);
    // Windowed frame FrameIdx of Wave (reflect padded) into Dst[0..NFFT-1].
    procedure LoadWindowedFrame(Wave: TNNetVolume; FrameIdx: integer;
      var Dst: array of double);
    // FFT path: frames FrameIdx and, when HasSecond, FrameIdx + 1 into A and B.
    procedure ComputeFramePairBins(Wave: TNNetVolume; FrameIdx: integer;
      HasSecond: boolean; ReAPtr, ImAPtr, ReBPtr, ImBPtr: TNeuralFloatArrPtr);
  public
    constructor Create(NFFT, HopLength: integer);
    // 1 + SampleCount div HopLength for an even NFFT (torch's center=True count).
    function FrameCount(SampleCount: integer): integer;
    // Re and Im of every frame of the mono Wave (its FData in order).
    procedure Transform(Wave, Re, Im: TNNetVolume);
    // MagnitudePhase: (FrameCount, 1, 2 * BinCount); Depth 0..BinCount-1 is
    // |X| (torch.abs), the rest angle(X) in [-pi, pi] (torch.angle, atan2).
    procedure TransformToMagnitudePhase(Wave, MagnitudePhase: TNNetVolume);
    property NFFT: integer read FNFFT;
    property HopLength: integer read FHopLength;
    property BinCount: integer read FBinCount;
    // Create picks by NFFT (measured threshold); writable to force a path.
    property UseFFT: boolean read FUseFFT write SetUseFFT;
  end;

  // Reusable inverse STFT (ISTFTOverlapAddReIm / ISTFTCenteredMagnitudePhase):
  // window, twiddles and FFT plan built in Create; scratch only grows. Coded by Claude (AI).
  TNNetInverseSTFT = class(TObject)
  private
    FNFFT, FHopLength, FBinCount: integer;
    FUseFFT: boolean;
    FWindow, FWindowSquared, FCosTab, FSinTab: array of double;
    FFftRe, FFftIm: array of double;
    FFftPlan: TRealFFTPlan;
    FAccSig, FAccEnv: array of double;
    FRe, FIm: TNNetVolume;
    // Overlap-adds every frame into FAccSig / FAccEnv; returns the uncentred length.
    function OverlapAdd(Re, Im: TNNetVolume): integer;
    // Wave := FAccSig / FAccEnv over [FirstSample, FirstSample + SampleCount).
    procedure NormalizeInto(Wave: TNNetVolume; FirstSample, SampleCount: integer);
  public
    constructor Create(NFFT, HopLength: integer);
    destructor Destroy(); override;
    // Same result as ISTFTOverlapAddReIm(Re, Im, Wave, NFFT, HopLength).
    procedure TransformReIm(Re, Im, Wave: TNNetVolume);
    // Same result as ISTFTCenteredMagnitudePhase(Magnitude, Phase, Wave, NFFT, HopLength).
    procedure TransformCenteredMagnitudePhase(Magnitude, Phase, Wave: TNNetVolume);
    property NFFT: integer read FNFFT;
    property HopLength: integer read FHopLength;
  end;

  // How much TNNetSteadyNoiseReducer takes away (csNoiseReduction...).
  TNNetNoiseReductionStrength = (nrsLight, nrsMedium, nrsStrong);
  // Samples FirstSample..FirstSample+SampleCount-1 of a sound, from FData[0] of one volume per channel.
  TNNetSoundBlockEvent = procedure(FirstSample, SampleCount: integer;
    const Channels: array of TNNetVolume) of object;
  // Fraction: 0 to 1 of Listen (IsListening) or of Reduce. An exception raised here ends it.
  TNNetNoiseReductionStepEvent = procedure(IsListening: boolean;
    Fraction: double) of object;

const
  // The gain, in dB, of a frequency that holds only noise.
  csNoiseReductionFloorDb: array[TNNetNoiseReductionStrength] of double =
    (-8, -14, -22);
  // How many times the measured noise power is taken off.
  csNoiseReductionNoiseWeight: array[TNNetNoiseReductionStrength] of double =
    (1.5, 2, 2.5);

type
  // Lowers steady noise (fan, hiss, hum) by spectral subtraction: Listen measures the noise
  // in the quietest moments, Reduce lowers each frequency where little more than noise is.
  // Both read the sound in blocks through OnRead (floats, -1 to 1). Coded by Claude (AI).
  TNNetSteadyNoiseReducer = class(TObject)
  private
    type
      // Per channel and segment (HopLength samples): sum and sum of squares.
      TSegmentSums = array of array of record Sum, SumSqr: double; end;
    var
    FNFFT, FHopLength, FChannelCount, FBlockSegmentCount: integer;
    FSampleCount, FSegmentCount: integer;
    FForwardSTFT: TNNetForwardSTFT;
    FInverseSTFT: TNNetInverseSTFT;
    // One per channel.
    FBlock, FRe, FIm: array of TNNetVolume;
    FPower, FGain, FWave: TNNetVolume;
    // The STFT frames in the quietest moments, ascending.
    FNoiseFrames: array of integer;
    // Mean power per channel and frequency in FNoiseFrames, smoothed as the sound's is.
    FNoisePower: array of TNeuralFloatDynArr;
    FIsSilent, FHasQuietPart: boolean;
    FNoiseBeforeDb, FNoiseAfterDb: double;
    FOnRead, FOnWrite: TNNetSoundBlockEvent;
    FOnStep: TNNetNoiseReductionStepEvent;
    procedure DoStep(IsListening: boolean; Fraction: double);
    // Fills FBlock through OnRead.
    procedure ReadBlock(FirstSample, SampleCount: integer);
    // FBlock's whole segments, the first of them FirstSegment of the sound.
    procedure AddSegmentSums(var Sums: TSegmentSums; FirstSegment: integer);
    // Whether one of the 8 segments around STFT frame FramePos is digital silence.
    function HasSilenceAround(const Sums: TSegmentSums; FramePos: integer): boolean;
    // Power, without its mean, of these 8 segments.
    function LevelAround(const Sums: TSegmentSums; FramePos: integer): double;
    function NoiseDb(const Sums: TSegmentSums): double;
    procedure FindNoiseFrames(const Sums: TSegmentSums);
    procedure MeasureNoise();
    // FPower := |FRe + i FIm|^2 of Channel.
    procedure ComputePower(Channel: integer);
    // FGain := the largest gain of any channel, from FRe and FIm.
    procedure ComputeGain(FloorGain, NoiseWeight: TNeuralFloat);
  public
    constructor Create(SampleRate, ChannelCount: integer);
    destructor Destroy(); override;
    // Reads the whole sound; sets IsSilent, HasQuietPart and NoiseBeforeDb.
    procedure Listen(SampleCount: integer);
    // Reads the sound again and gives the result to OnWrite in order; after Listen, not IsSilent.
    procedure Reduce(FloorDb, NoiseWeight: double); overload;
    procedure Reduce(Strength: TNNetNoiseReductionStrength); overload;
    // Listen refuses a shorter sound.
    function MinSampleCount(): integer;
    property OnRead: TNNetSoundBlockEvent read FOnRead write FOnRead;
    property OnWrite: TNNetSoundBlockEvent read FOnWrite write FOnWrite;
    property OnStep: TNNetNoiseReductionStepEvent read FOnStep write FOnStep;
    // Nowhere more than digital silence (-90 dBFS).
    property IsSilent: boolean read FIsSilent;
    // false: no clear pause, so what Listen measured may be part of the sound.
    property HasQuietPart: boolean read FHasQuietPart;
    // RMS level of the quietest moments in dBFS, in the sound and in the result.
    property NoiseBeforeDb: double read FNoiseBeforeDb;
    property NoiseAfterDb: double read FNoiseAfterDb;
    property NFFT: integer read FNFFT;
    // Segments Reduce writes at a time; the result does not depend on it.
    property BlockSegmentCount: integer read FBlockSegmentCount write FBlockSegmentCount;
  end;

  // hn-NSF source (SourceModuleHnNSF + SineGen of iSTFTNet / StyleTTS2 / Kokoro,
  // no pulse mode): F0 per frame -> merged excitation per sample, torch's float32
  // steps reproduced. Zero noise by default; RandomNoise (seeded Gaussian noise
  // + random initial phase) cannot match a torch oracle. Coded by Claude (AI).
  TNNetHarmonicSource = class(TObject)
  private
    FSampleRate, FUpsampleScale, FHarmonicCount: integer;
    FSineAmp, FNoiseStd, FVoicedThreshold: TNeuralFloat;
    FMergeWeights: TNeuralFloatDynArr;
    FMergeBias: TNeuralFloat;
    FRandomNoise: boolean;
    FNoiseSeed: cardinal;
    // Phase (radians x UpsampleScale) per down-sampled frame, harmonic-minor.
    FFramePhase: TNeuralFloatDynArr;
    FInitialCycles: TNeuralFloatDynArr;
    FCycleSums: array of double;
    FGaussianSource: TNNetVolume;
    // Torch's nearest upsampling: the F0 frame read by sample SampleIdx.
    function NearestFrame(SampleIdx, FrameCount: integer;
      NearestScale: Single): integer; {$IFDEF Release} inline; {$ENDIF}
    // (f0 * Harmonic / SampleRate) mod 1, torch's float32 remainder.
    function HarmonicCycles(F0: Single; Harmonic: integer): Single;
      {$IFDEF Release} inline; {$ENDIF}
  public
    constructor Create(SampleRate, UpsampleScale, HarmonicCount: integer;
      SineAmp: TNeuralFloat = 0.1; NoiseStd: TNeuralFloat = 0.003;
      VoicedThreshold: TNeuralFloat = 0);
    destructor Destroy(); override;
    // l_linear: Weights[HarmonicCount] (fundamental first) and the bias.
    procedure SetMergeWeights(const Weights: array of TNeuralFloat;
      Bias: TNeuralFloat);
    function SampleCount(FrameCount: integer): integer;
    // F0Upsampled and Voicing (1 where F0 > VoicedThreshold, else 0) per
    // sample, (SampleCount, 1, 1) each, from F0Frames (its FData in order).
    procedure ComputeUpsampledF0AndVoicing(F0Frames, F0Upsampled,
      Voicing: TNNetVolume);
    // The merged excitation tanh(Linear(sines * uv + noise)), (SampleCount, 1, 1).
    procedure Compute(F0Frames, HarmonicSource: TNNetVolume);
    property HarmonicCount: integer read FHarmonicCount;
    property UpsampleScale: integer read FUpsampleScale;
    // Seeded from NoiseSeed; each Compute continues the sequence.
    property RandomNoise: boolean read FRandomNoise write FRandomNoise;
    property NoiseSeed: cardinal read FNoiseSeed write FNoiseSeed;
  end;

// MIXED-precision dot product: WS is Single, XD is Double, the accumulation is
// Double. This is the shape of every contraction where a Single weight/filter
// row meets a Double activation row (the chroma filter bank here, the Mimi
// transformer projections and RVQ scan, the DAC in_proj) and widening the
// Single side in memory is not affordable.
// The naive form (one accumulator, the Single read used directly as a multiply
// operand) compiles to `cvtss2sd mem,%xmmN` reusing ONE scratch register: that
// instruction preserves the register's upper half, so every conversion carries
// a false dependency on the previous one and the loop serializes at ~6-8
// cycles/element regardless of how many accumulators are declared. Loading each
// weight into its own Double local forces distinct destination registers and
// breaks that chain; with four independent accumulators on top, the loop drops
// to ~1.4 cycles/element (measured 5.5-5.6x at N = 1024 and N = 8193; rdtscp,
// min of 60 interleaved rounds, pinned).
// The 4-way split reassociates the sum the same way the all-Double dot helpers
// do, and the result is build-independent (no per-config asm path).
// Coded by Claude (AI).
function DotProductSD(WS: PSingle; XD: PDouble; N: integer): Double;

implementation

const
  csWhisperNFFT = 400;      // STFT window (25 ms at 16 kHz)
  csWhisperHop = 160;       // hop (10 ms at 16 kHz)
  csWhisperSampleRate = 16000;
  csWhisperMaxFreq = 8000.0;
  csResampleLanczosA = 4;   // sinc lobes per side for the resampler kernel
  csWhisperMelFloor = 1e-10;

function DotProductSD(WS: PSingle; XD: PDouble; N: integer): Double;
var
  i, n4: integer;
  s0, s1, s2, s3, w0, w1, w2, w3: Double;
begin
  s0 := 0; s1 := 0; s2 := 0; s3 := 0;
  n4 := N and (not 3);
  i := 0;
  while i < n4 do
  begin
    w0 := WS[i];   w1 := WS[i+1];
    w2 := WS[i+2]; w3 := WS[i+3];
    s0 := s0 + w0 * XD[i];
    s1 := s1 + w1 * XD[i+1];
    s2 := s2 + w2 * XD[i+2];
    s3 := s3 + w3 * XD[i+3];
    Inc(i, 4);
  end;
  while i < N do
  begin
    w0 := WS[i];
    s0 := s0 + w0 * XD[i];
    Inc(i);
  end;
  Result := (s0 + s1) + (s2 + s3);
end;

procedure ReadWav16Header(Stream: TStream; const SourceName: string;
  out NumChannels: word; out SampleRate, FrameCount: longword);
var
  ChunkId, RiffType: array[0..3] of AnsiChar;
  ChunkSize, ByteRate: longword;
  AudioFormat, BlockAlign, BitsPerSample: word;
  HasFormat: boolean;
  ChunkEnd: int64;

  procedure RaiseProblem(const Problem: string);
  begin
    raise Exception.Create('ReadWav16Header: ' + Problem + ' in ' + SourceName);
  end;

  procedure ReadExact(out Buf; Count: integer);
  begin
    if Stream.Read(Buf, Count) <> Count then RaiseProblem('unexpected end of file');
  end;

begin
  NumChannels := 0;
  SampleRate := 0;
  FrameCount := 0;
  HasFormat := false;
  ReadExact(ChunkId, 4);
  ReadExact(ChunkSize, 4);
  ReadExact(RiffType, 4);
  if (ChunkId <> 'RIFF') or (RiffType <> 'WAVE') then
    RaiseProblem('no RIFF/WAVE header');
  // Walk the chunks: "fmt " must precede "data".
  while Stream.Position + 8 <= Stream.Size do
  begin
    ReadExact(ChunkId, 4);
    ReadExact(ChunkSize, 4);
    // A chunk of odd size has a pad byte.
    ChunkEnd := Stream.Position + int64(ChunkSize) + (ChunkSize and 1);
    if ChunkId = 'fmt ' then
    begin
      if ChunkSize < 16 then RaiseProblem('malformed fmt chunk');
      ReadExact(AudioFormat, 2);
      ReadExact(NumChannels, 2);
      ReadExact(SampleRate, 4);
      ReadExact(ByteRate, 4);
      ReadExact(BlockAlign, 2);
      ReadExact(BitsPerSample, 2);
      if AudioFormat <> 1 then
        RaiseProblem(Format('format %d instead of uncompressed PCM (format 1)',
          [AudioFormat]));
      if BitsPerSample <> 16 then
        RaiseProblem(Format('%d-bit instead of 16-bit samples', [BitsPerSample]));
      if NumChannels < 1 then RaiseProblem('zero channels');
      HasFormat := true;
    end
    else if ChunkId = 'data' then
    begin
      if not HasFormat then RaiseProblem('"data" before "fmt "');
      // Tolerates a cut file: only the frames present count.
      FrameCount := Min(int64(ChunkSize), Stream.Size - Stream.Position) div
        (2 * NumChannels);
      exit;
    end;
    Stream.Seek(ChunkEnd, soBeginning);
  end;
  RaiseProblem('no "data" chunk');
end;

function LoadWav16ToVolume(const FileName: string;
  Samples: TNNetVolume): integer;
var
  FS: TFileStream;
  NumChannels: word;
  SampleRate, FrameCount: longword;
  FrameCnt, NumFrames, ChCnt: integer;
  NumFramesM1, NumChannelsM1, fBase: integer;
  Raw: array of smallint;
  Acc, InvScale: double;
begin
  FS := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
  try
    ReadWav16Header(FS, FileName, NumChannels, SampleRate, FrameCount);
    if int64(FrameCount) * NumChannels * 2 > MaxInt then
      raise Exception.Create('LoadWav16ToVolume: more than 2 GiB of samples in ' +
        FileName);
    NumFrames := FrameCount;
    SetLength(Raw, NumFrames * NumChannels);
    if NumFrames > 0 then
      FS.ReadBuffer(Raw[0], NumFrames * NumChannels * 2);
  finally
    FS.Free;
  end;
  Samples.ReSize(NumFrames, 1, 1);
  NumFramesM1 := NumFrames - 1;
  NumChannelsM1 := NumChannels - 1;
  // Invariant per-frame base (#11) and the two constant divides folded
  // into one reciprocal multiply (#5).
  InvScale := 1.0 / (NumChannels * 32768.0);
  // Mono is the common case: unswitch it so the frame loop is a plain
  // scale instead of a one-trip channel-average nest (#3).
  if NumChannels = 1 then
  begin
    for FrameCnt := 0 to NumFramesM1 do
      Samples.FData[FrameCnt] := Raw[FrameCnt] * InvScale;
  end
  else
  begin
    for FrameCnt := 0 to NumFramesM1 do
    begin
      fBase := FrameCnt * NumChannels;
      Acc := 0;
      for ChCnt := 0 to NumChannelsM1 do
        Acc := Acc + Raw[fBase + ChCnt];
      Samples.FData[FrameCnt] := Acc * InvScale;
    end;
  end;
  Result := SampleRate;
end;

function ResampleVolume(Wave: TNNetVolume; SourceRate, TargetRate: integer): TNNetVolume;
const
  // Cap on the polyphase table (weights). Beyond this the per-tap kernel
  // evaluation below is used instead; only reached for a rate pair whose
  // reduced denominator is enormous (near-coprime rates).
  cMaxPolyphaseEntries = 1 shl 20;
var
  NIn, NOut, OutCnt, J, JLo, JHi: integer;
  NOutM1, NInM1: integer;
  Ratio, Cutoff, SrcPos, Center, X, Acc, WSum, W, PiX, PiXA: double;
  AOverRatio, InvRatio: double;
  TwoCutoff, TwoPiCutoff, PiOverA: double;
  FC: integer;
  // Polyphase decomposition: SrcPos = OutCnt * S / P in lowest terms, so the
  // fractional part - and therefore the whole tap-weight vector - takes only P
  // distinct values, indexed by the numerator Num = (OutCnt * S) mod P.
  UsePoly: boolean;
  NumPhases, PhaseStepInt, PhaseStepFrac, Num, IntBase: integer;
  MaxTaps, TapCnt, TapCntM1, RelLo, WBase, T, TLo, THi, J0, G, A, B: integer;
  Frac: double;
  PhaseW, PhaseWSumInv: array of double;
  PhaseLo, PhaseCnt: array of integer;

  // Lanczos-windowed sinc at offset T (in input-sample units), low-passed at
  // Cutoff (cycles per input sample, <= 0.5). Returns the kernel weight.
  function LanczosKernel(T: double): double;
  var
    AT: double;
  begin
    AT := Abs(T);
    if AT < 1e-12 then
    begin
      Result := TwoCutoff;
      exit;
    end;
    if AT >= csResampleLanczosA then
    begin
      Result := 0.0;
      exit;
    end;
    // sinc(2*Cutoff*T) low-pass, windowed by the Lanczos lobe sinc(T/A).
    PiX := TwoPiCutoff * T;
    PiXA := PiOverA * T;
    Result := TwoCutoff * (Sin(PiX) / PiX) * (Sin(PiXA) / PiXA);
  end;

begin
  if (SourceRate <= 0) or (TargetRate <= 0) then
    raise Exception.Create('ResampleVolume: sample rates must be positive.');
  Result := TNNetVolume.Create;
  NIn := Wave.Size;
  // FAST PATH: identical rates -> bit-identical copy, no kernel evaluated.
  if SourceRate = TargetRate then
  begin
    Result.ReSize(NIn, 1, 1);
    if NIn > 0 then
      Move(Wave.FData[0], Result.FData[0], NIn * csNeuralFloatSize);
    exit;
  end;
  NOut := Round(NIn * (TargetRate / SourceRate));
  Result.ReSize(NOut, 1, 1);
  if (NIn = 0) or (NOut = 0) then exit;

  Ratio := TargetRate / SourceRate;
  // Anti-alias cutoff: input Nyquist when upsampling (Ratio>=1, Cutoff=0.5),
  // lowered to the OUTPUT Nyquist when downsampling (Cutoff=0.5*Ratio). The
  // kernel half-width grows by 1/min(1,Ratio) so it still spans A output lobes.
  if Ratio >= 1.0 then
    Cutoff := 0.5
  else
    Cutoff := 0.5 * Ratio;

  NOutM1 := NOut - 1;
  NInM1 := NIn - 1;   // last valid input index, invariant across the tap loop (#5)
  // Downsampling kernel half-width 1/Ratio is call-invariant (rule #5).
  AOverRatio := csResampleLanczosA / Ratio;
  InvRatio := 1.0 / Ratio;   // reciprocal hoisted; multiply per output sample (#5)
  // Cutoff-derived kernel constants: invariant for the whole call (#5), read by
  // the nested LanczosKernel instead of recomputing per tap.
  TwoCutoff := 2.0 * Cutoff;
  TwoPiCutoff := Pi * TwoCutoff;
  PiOverA := Pi / csResampleLanczosA;

  // Reduce TargetRate/SourceRate to lowest terms: NumPhases distinct phases,
  // each advancing the input position by S = SourceRate/G input samples.
  A := SourceRate;
  B := TargetRate;
  while B <> 0 do
  begin
    G := A mod B;
    A := B;
    B := G;
  end;
  G := A;
  NumPhases := TargetRate div G;
  PhaseStepInt := (SourceRate div G) div NumPhases;
  PhaseStepFrac := (SourceRate div G) mod NumPhases;
  if Ratio >= 1.0 then
    MaxTaps := 2 * csResampleLanczosA
  else
    MaxTaps := 2 * Ceil(AOverRatio) + 4;   // safe bound on Ceil(f+A/r)-Floor(f-A/r)+1
  // Worth building only when the table is bounded AND there are at least as
  // many output samples as phases - otherwise building it evaluates more taps
  // than the direct path below would.
  UsePoly := (NumPhases <= cMaxPolyphaseEntries div MaxTaps) and
    (NumPhases <= NOut);

  if UsePoly then
  begin
    // Build the NumPhases x MaxTaps kernel table once (this is a cold load-time
    // path, so the allocation is legal) and the inner loop becomes a table read
    // plus a multiply-accumulate instead of two Sin calls and two divides.
    SetLength(PhaseW, NumPhases * MaxTaps);
    SetLength(PhaseWSumInv, NumPhases);
    SetLength(PhaseLo, NumPhases);
    SetLength(PhaseCnt, NumPhases);
    for Num := 0 to NumPhases - 1 do
    begin
      Frac := Num / NumPhases;
      if Ratio >= 1.0 then
      begin
        // Floor(IntBase + Frac) = IntBase because 0 <= Frac < 1.
        RelLo := -csResampleLanczosA + 1;
        TapCnt := 2 * csResampleLanczosA;
      end
      else
      begin
        RelLo := Floor(Frac - AOverRatio);
        TapCnt := Ceil(Frac + AOverRatio) - RelLo + 1;
      end;
      PhaseLo[Num] := RelLo;
      PhaseCnt[Num] := TapCnt;
      WBase := Num * MaxTaps;
      WSum := 0.0;
      for T := 0 to TapCnt - 1 do
      begin
        W := LanczosKernel(Frac - (RelLo + T));
        PhaseW[WBase + T] := W;
        WSum := WSum + W;
      end;
      // Store the reciprocal: the interior branch below normalizes by a
      // multiply. A zero total keeps the old behaviour (an all-zero kernel row
      // wrote an exact 0.0, never a division result).
      if WSum <> 0.0 then
        PhaseWSumInv[Num] := 1.0 / WSum
      else
        PhaseWSumInv[Num] := 0.0;
    end;

    Num := 0;
    IntBase := 0;
    for OutCnt := 0 to NOutM1 do
    begin
      TapCntM1 := PhaseCnt[Num] - 1;
      WBase := Num * MaxTaps;
      J0 := IntBase + PhaseLo[Num];
      // Clamp the tap range to the valid input span once, so the inner loop
      // carries no per-tap bounds test (#20).
      TLo := 0;
      if J0 < 0 then TLo := -J0;
      THi := TapCntM1;
      if J0 + THi > NInM1 then THi := NInM1 - J0;
      if (TLo = 0) and (THi = TapCntM1) then
      begin
        // Interior sample: every tap is in range, so the whole tap loop is the
        // Single wave against the Double kernel row - exactly DotProductSD, and
        // the normalizer is the phase's precomputed reciprocal (#13/#21).
        Result.FData[OutCnt] := DotProductSD(@Wave.FData[J0], @PhaseW[WBase],
          TapCntM1 + 1) * PhaseWSumInv[Num];
      end
      else
      begin
        Acc := 0.0;
        WSum := 0.0;
        for T := TLo to THi do
        begin
          W := PhaseW[WBase + T];
          Acc := Acc + W * Wave.FData[J0 + T];
          WSum := WSum + W;
        end;
        if WSum <> 0.0 then
          Result.FData[OutCnt] := Acc / WSum
        else
          Result.FData[OutCnt] := 0.0;
      end;
      // Exact rational advance of the input position: no accumulated rounding.
      Inc(IntBase, PhaseStepInt);
      Inc(Num, PhaseStepFrac);
      if Num >= NumPhases then
      begin
        Dec(Num, NumPhases);
        Inc(IntBase);
      end;
    end;
    exit;
  end;

  for OutCnt := 0 to NOutM1 do
  begin
    // Position of this output sample expressed in INPUT-sample coordinates.
    SrcPos := OutCnt * InvRatio;
    Center := SrcPos;
    // Kernel support in input samples: A lobes scaled by the cutoff stretch.
    if Ratio >= 1.0 then
    begin
      FC := Floor(Center);
      JLo := FC - csResampleLanczosA + 1;
      JHi := FC + csResampleLanczosA;
    end
    else
    begin
      JLo := Floor(Center - AOverRatio);
      JHi := Ceil(Center + AOverRatio);
    end;
    Acc := 0.0;
    WSum := 0.0;
    for J := JLo to JHi do
    begin
      if (J < 0) or (J > NInM1) then continue;
      X := Center - J;
      W := LanczosKernel(X);
      if W = 0.0 then continue;
      Acc := Acc + W * Wave.FData[J];
      WSum := WSum + W;
    end;
    if WSum <> 0.0 then
      Result.FData[OutCnt] := Acc / WSum
    else
      Result.FData[OutCnt] := 0.0;
  end;
end;

function ResampleVolumeTo16k(Wave: TNNetVolume; SourceRate: integer): TNNetVolume;
begin
  Result := ResampleVolume(Wave, SourceRate, csWhisperSampleRate);
end;

function LoadWavResampledToVolume(const FileName: string; Samples: TNNetVolume;
  TargetRate: integer = 16000): integer;
var
  SrcRate: integer;
  Resampled: TNNetVolume;
begin
  SrcRate := LoadWav16ToVolume(FileName, Samples);
  if SrcRate <> TargetRate then
  begin
    Resampled := ResampleVolume(Samples, SrcRate, TargetRate);
    try
      Samples.Copy(Resampled);
    finally
      Resampled.Free;
    end;
  end;
  Result := TargetRate;
end;

procedure WriteWav16Header(Stream: TStream; NumChannels: word;
  SampleRate, FrameCount: longword);
var
  DataBytes, ByteRate, FileTail, ChunkSize16: longword;
  BlockAlign, BitsPerSample, AudioFormat: word;

  procedure WriteTag(const Tag: string);
  var
    A: array[0..3] of AnsiChar;
    k: integer;
  begin
    for k := 0 to 3 do A[k] := AnsiChar(Tag[k + 1]);
    Stream.WriteBuffer(A, 4);
  end;

begin
  BitsPerSample := 16;
  AudioFormat := 1;            // PCM
  BlockAlign := NumChannels * (BitsPerSample div 8);
  // The RIFF size fields are 32 bits: 36 header bytes plus the data must fit.
  if QWord(FrameCount) * BlockAlign + 36 > High(longword) then
    raise Exception.Create('WriteWav16Header: the audio is too long for a WAV file ' +
      '(more than 4 GiB of samples).');
  ByteRate := SampleRate * BlockAlign;
  DataBytes := FrameCount * BlockAlign;
  ChunkSize16 := 16;
  // RIFF chunk size = 4 ("WAVE") + (8 + 16) fmt + (8 + DataBytes) data.
  FileTail := 4 + (8 + 16) + (8 + DataBytes);
  WriteTag('RIFF');
  Stream.WriteBuffer(FileTail, 4);
  WriteTag('WAVE');
  WriteTag('fmt ');
  Stream.WriteBuffer(ChunkSize16, 4);
  Stream.WriteBuffer(AudioFormat, 2);
  Stream.WriteBuffer(NumChannels, 2);
  Stream.WriteBuffer(SampleRate, 4);
  Stream.WriteBuffer(ByteRate, 4);
  Stream.WriteBuffer(BlockAlign, 2);
  Stream.WriteBuffer(BitsPerSample, 2);
  WriteTag('data');
  Stream.WriteBuffer(DataBytes, 4);
end;

procedure SaveVolumeToWav16(Samples: TNNetVolume; const FileName: string;
  SampleRate: integer = 16000);
var
  FS: TFileStream;
  NumFrames, i: integer;
  NumFramesM1: integer;
  Raw: array of smallint;
  V: TNeuralFloat;
  Scaled: double;
begin
  NumFrames := Samples.Size;
  SetLength(Raw, NumFrames);
  NumFramesM1 := NumFrames - 1;
  for i := 0 to NumFramesM1 do
  begin
    V := Samples.FData[i];
    if V > 1.0 then V := 1.0
    else if V < -1.0 then V := -1.0;
    // Scale by 32768 to be the exact inverse of LoadWav16ToVolume (which
    // divides by 32768), clamped to the int16 range so +1.0 does not overflow.
    Scaled := Round(V * 32768.0);
    if Scaled > 32767 then Scaled := 32767
    else if Scaled < -32768 then Scaled := -32768;
    // Scaled is already integral from the Round above; Trunc is exact (#4).
    Raw[i] := smallint(Trunc(Scaled));
  end;

  FS := TFileStream.Create(FileName, fmCreate);
  try
    WriteWav16Header(FS, 1, longword(SampleRate), longword(NumFrames));
    if NumFrames > 0 then
      FS.WriteBuffer(Raw[0], NumFrames * 2);
  finally
    FS.Free;
  end;
end;

// Slaney-scale frequency conversion (transformers.audio_utils
// hertz_to_mel/mel_to_hertz with mel_scale="slaney"): linear below 1 kHz
// (3 mel per 200 Hz), logarithmic above (27 mel per factor of 6.4).
function HertzToMelSlaney(Freq: double): double;
begin
  if Freq >= 1000.0 then
    Result := 15.0 + Ln(Freq / 1000.0) * (27.0 / Ln(6.4))
  else
    Result := 3.0 * Freq / 200.0;
end;

function MelToHertzSlaney(Mels: double): double;
begin
  if Mels >= 15.0 then
    Result := 1000.0 * Exp((Ln(6.4) / 27.0) * (Mels - 15.0))
  else
    Result := 200.0 * Mels / 3.0;
end;

function SplitTwoFactors(N: integer; out N1, N2: integer): boolean;
var
  I, Root: integer;
begin
  N1 := N;
  N2 := 1;
  Result := False;
  if N < 4 then Exit;
  Root := Trunc(Sqrt(N * 1.0));
  // Guard against a sqrt that landed one below the true integer root.
  while (Root + 1) * (Root + 1) <= N do Inc(Root);
  for I := Root downto 2 do
    if N mod I = 0 then
    begin
      N1 := I;
      N2 := N div I;
      Exit(True);
    end;
end;

procedure RealFramePowerSpectrum(const Frame: array of double;
  N, NumBins, N1, N2: integer;
  const CosTab, SinTab: array of double;
  var ScrRe, ScrIm, PowerOut: array of double);
var
  K, K1, K2, N1Cnt, N2Cnt, NM1, N1M1, N2M1, NumBinsM1: integer;
  Tw, TwStep, TwFix, SrcIdx, DstBase: integer;
  Re, Im, Br, Bi, C, S, V: double;
begin
  NM1 := N - 1;
  NumBinsM1 := NumBins - 1;
  if (N1 < 2) or (N2 < 2) or (N1 * N2 <> N) then
  begin
    // Direct evaluation: the correct path for a prime N (and the reference the
    // decomposition below is checked against).
    for K := 0 to NumBinsM1 do
    begin
      Re := 0.0;
      Im := 0.0;
      Tw := 0;
      for N1Cnt := 0 to NM1 do
      begin
        V := Frame[N1Cnt];
        Re := Re + V * CosTab[Tw];
        Im := Im + V * SinTab[Tw];
        Inc(Tw, K);
        if Tw >= N then Dec(Tw, N);
      end;
      PowerOut[K] := Re * Re + Im * Im;
    end;
    Exit;
  end;

  N1M1 := N1 - 1;
  N2M1 := N2 - 1;
  // Cooley-Tukey with n = N2*n1 + n2 and k = k1 + N1*k2.
  //
  // Stage 1: for every n2, a length-N1 DFT down the stride-N2 subsequence,
  //   A[n2][k1] = sum_n1 Frame[N2*n1 + n2] * W^(N2*n1*k1),
  // immediately multiplied by the stage twiddle W^(n2*k1). W^j is read off the
  // fundamental table at j mod N, so no second table is needed. The result is
  // stored k1-major so stage 2 walks it contiguously.
  //
  // Both twiddle indices are already reduced, so no `mod N` is needed here: the
  // guard above establishes N1*N2 = N, and K1 <= N1-1, N2Cnt <= N2-1, hence
  // N2*K1 <= N - N2 < N and N2Cnt*K1 <= (N1-1)*(N2-1) = N - N1 - N2 + 1 < N.
  // Both also advance by a constant per K1 step (N2 and N2Cnt respectively), so
  // they are carried by addition instead of recomputed (#6).
  for N2Cnt := 0 to N2M1 do
  begin
    TwStep := 0;
    TwFix := 0;
    for K1 := 0 to N1M1 do
    begin
      Re := 0.0;
      Im := 0.0;
      Tw := 0;
      SrcIdx := N2Cnt;
      for N1Cnt := 0 to N1M1 do
      begin
        V := Frame[SrcIdx];
        Re := Re + V * CosTab[Tw];
        Im := Im + V * SinTab[Tw];
        Inc(Tw, TwStep);
        if Tw >= N then Dec(Tw, N);
        Inc(SrcIdx, N2);
      end;
      C := CosTab[TwFix];
      S := SinTab[TwFix];
      DstBase := K1 * N2 + N2Cnt;
      ScrRe[DstBase] := Re * C - Im * S;
      ScrIm[DstBase] := Re * S + Im * C;
      Inc(TwStep, N2);
      Inc(TwFix, N2Cnt);
    end;
  end;

  // Stage 2: for every k1, a length-N2 DFT over n2 evaluated only at the k2
  //   whose output bin k = k1 + N1*k2 falls inside the requested range.
  for K1 := 0 to N1M1 do
  begin
    DstBase := K1 * N2;
    K := K1;
    K2 := 0;
    // Same reduction argument as stage 1: K2 <= N2-1 so N1*K2 <= N - N1 < N,
    // and the index advances by N1 per K2 step (#6).
    TwStep := 0;
    while (K <= NumBinsM1) and (K2 <= N2M1) do
    begin
      Re := 0.0;
      Im := 0.0;
      Tw := 0;
      for N2Cnt := 0 to N2M1 do
      begin
        Br := ScrRe[DstBase + N2Cnt];
        Bi := ScrIm[DstBase + N2Cnt];
        C := CosTab[Tw];
        S := SinTab[Tw];
        Re := Re + Br * C - Bi * S;
        Im := Im + Br * S + Bi * C;
        Inc(Tw, TwStep);
        if Tw >= N then Dec(Tw, N);
      end;
      PowerOut[K] := Re * Re + Im * Im;
      Inc(K2);
      Inc(TwStep, N1);
      K := K1 + N1 * K2;
    end;
  end;
end;

procedure ComputeWhisperLogMel(Samples: TNNetVolume; Mel: TNNetVolume;
  NumMelBins: integer = 80; NumFrames: integer = 3000);
var
  NumSamples, NumBins, NumStftFrames: integer;
  NumSamplesM1, NumBinsM1, NumMelBinsM1, NumMelBinsP1, NFFTM1: integer;
  NumStftFramesM1, NumFramesM1: integer;
  Wave: array of double;          // padded/truncated waveform
  Window: array of double;        // periodic hann
  CosTab, SinTab: array of double; // (NumBins x NFFT) DFT twiddles
  FilterBank: array of double;    // (NumBins x NumMelBins) triangular bank
  FilterFreqs: array of double;   // NumMelBins + 2 triangle corner freqs
  MelBinLo, MelBinHi: array of integer; // per-mel nonzero bin span
  Power: array of double;         // one frame's power spectrum
  LogMel: array of double;        // (NumFrames x NumMelBins)
  FrameBuf: array of double;      // one windowed frame (built once per frame)
  DftScrRe, DftScrIm: array of double; // mixed-radix stage-1 scratch (NFFT each)
  DftN1, DftN2: integer;          // csWhisperNFFT = DftN1 * DftN2
  SampleCnt, FrameCnt, BinCnt, MelCnt, TapCnt, FrameStart, SrcIdx: integer;
  MelMin, MelMax, FFTFreq, DownSlope, UpSlope, Tri: double;
  ReAcc, ImAcc, Acc, MaxLog, V, MaxLogM8: double;
  logFloor, invLn10, angStep, ang: double;
  twBase, rowBase, twIdx, idx, nCopy, nCopyM1, BinHi: integer;
  LastNZ: integer;                // conservative last index Wave may be nonzero at
  AllZero: boolean;

  // np.pad reflect indexing for the center pad (mirror WITHOUT the edge
  // sample). Only single-bounce reflection is needed: the pad (200) is
  // always shorter than the waveform (NumFrames*160 >= 400 in practice).
  function WaveAt(Idx: integer): double;
  begin
    if Idx < 0 then Idx := -Idx;
    if Idx >= NumSamples then Idx := 2 * NumSamples - 2 - Idx;
    Result := Wave[Idx];
  end;

begin
  if NumFrames < 3 then
    raise Exception.Create('ComputeWhisperLogMel: NumFrames must be >= 3.');
  if NumMelBins < 2 then
    raise Exception.Create('ComputeWhisperLogMel: NumMelBins must be >= 2.');
  NumSamples := NumFrames * csWhisperHop;
  NumBins := csWhisperNFFT div 2 + 1; // 201 one-sided rfft bins
  NumSamplesM1 := NumSamples - 1;
  NumBinsM1 := NumBins - 1;
  NumMelBinsM1 := NumMelBins - 1;
  NumMelBinsP1 := NumMelBins + 1;
  NFFTM1 := csWhisperNFFT - 1;
  NumFramesM1 := NumFrames - 1;

  // ---- pad / truncate to the fixed 30 s context ----
  // Hoist the Samples.Size getter out of the per-sample loop (#5/#13): copy the
  // first nCopy samples, then zero the tail. (Element-wise copy, not Move: Wave
  // is double while Samples.FData is single, so the widening conversion is
  // required and a byte-wise Move would be incorrect.)
  SetLength(Wave, NumSamples);
  nCopy := Samples.Size;
  if nCopy > NumSamples then nCopy := NumSamples;
  nCopyM1 := nCopy - 1;
  for SampleCnt := 0 to nCopyM1 do
    Wave[SampleCnt] := Samples.FData[SampleCnt];
  for SampleCnt := nCopy to NumSamplesM1 do
    Wave[SampleCnt] := 0.0;
  LastNZ := nCopyM1;   // everything from nCopy on was just zeroed

  // ---- periodic hann window (transformers window_function default) ----
  SetLength(Window, csWhisperNFFT);
  for TapCnt := 0 to NFFTM1 do
    Window[TapCnt] := 0.5 - 0.5 * Cos(2.0 * Pi * TapCnt / csWhisperNFFT);

  // ---- DFT twiddle tables (400 is not a power of two - direct rDFT) ----
  // cos/sin(2*pi*k*t/NFFT) depends only on (k*t) mod NFFT, so ONE fundamental
  // table of csWhisperNFFT entries replaces the (NumBins x NFFT) product table
  // (1.3 MB streamed per frame -> a 400-entry table that stays in cache).
  SetLength(CosTab, csWhisperNFFT);
  SetLength(SinTab, csWhisperNFFT);
  angStep := 2.0 * Pi / csWhisperNFFT;
  for TapCnt := 0 to NFFTM1 do
  begin
    ang := angStep * TapCnt;
    CosTab[TapCnt] := Cos(ang);
    SinTab[TapCnt] := Sin(ang);
  end;

  // ---- slaney mel filter bank (triangles in Hz, slaney-normed) ----
  MelMin := HertzToMelSlaney(0.0);
  MelMax := HertzToMelSlaney(csWhisperMaxFreq);
  SetLength(FilterFreqs, NumMelBins + 2);
  for MelCnt := 0 to NumMelBinsP1 do
    FilterFreqs[MelCnt] := MelToHertzSlaney(
      MelMin + (MelMax - MelMin) * MelCnt / (NumMelBins + 1));
  SetLength(FilterBank, NumBins * NumMelBins);
  // Each slaney triangle covers a short contiguous run of the 201 rfft
  // bins, so the projection only has to touch [MelBinLo, MelBinHi]; the
  // skipped taps are exact zeros, leaving the result bit-identical.
  SetLength(MelBinLo, NumMelBins);
  SetLength(MelBinHi, NumMelBins);
  for MelCnt := 0 to NumMelBinsM1 do
  begin
    MelBinLo[MelCnt] := NumBins;
    MelBinHi[MelCnt] := -1;
  end;
  for BinCnt := 0 to NumBinsM1 do
  begin
    FFTFreq := (csWhisperSampleRate div 2) * BinCnt / (NumBins - 1);
    for MelCnt := 0 to NumMelBinsM1 do
    begin
      DownSlope := (FFTFreq - FilterFreqs[MelCnt]) /
        (FilterFreqs[MelCnt + 1] - FilterFreqs[MelCnt]);
      UpSlope := (FilterFreqs[MelCnt + 2] - FFTFreq) /
        (FilterFreqs[MelCnt + 2] - FilterFreqs[MelCnt + 1]);
      Tri := DownSlope;
      if UpSlope < Tri then Tri := UpSlope;
      if Tri < 0.0 then Tri := 0.0;
      // slaney norm: ~constant energy per channel. Stored MEL-MAJOR so the mel
      // projection's inner (BinCnt) loop is contiguous (App E / rule #6).
      FilterBank[MelCnt * NumBins + BinCnt] := Tri *
        (2.0 / (FilterFreqs[MelCnt + 2] - FilterFreqs[MelCnt]));
      if Tri > 0.0 then
      begin
        if BinCnt < MelBinLo[MelCnt] then MelBinLo[MelCnt] := BinCnt;
        MelBinHi[MelCnt] := BinCnt;
      end;
    end;
  end;

  // ---- framed power spectrum -> mel -> log10 ----
  // The center pad gives 1 + NumSamples/hop frames; the LAST one is
  // dropped by WhisperFeatureExtractor (log_spec[:, :-1]), so only the
  // first NumFrames frames are ever computed here.
  NumStftFrames := NumFrames;
  NumStftFramesM1 := NumStftFrames - 1;
  SetLength(Power, NumBins);
  SetLength(LogMel, NumStftFrames * NumMelBins);
  // One-shot windowed-frame scratch (preprocessing, not a Compute path).
  SetLength(FrameBuf, csWhisperNFFT);
  // Mixed-radix scratch, allocated once for the whole call. csWhisperNFFT is
  // 400 = 20*20, so the per-frame spectrum costs ~N*(20+20) instead of
  // ~N*NumBins; SplitTwoFactors falling through leaves the direct evaluation.
  SetLength(DftScrRe, csWhisperNFFT);
  SetLength(DftScrIm, csWhisperNFFT);
  if not SplitTwoFactors(csWhisperNFFT, DftN1, DftN2) then
  begin
    DftN1 := 0;
    DftN2 := 0;
  end;
  // log10 constants hoisted out of the frame/mel loops (rule #5).
  invLn10 := 1.0 / Ln(10.0);
  logFloor := Ln(csWhisperMelFloor) * invLn10;
  MaxLog := -1e30;
  for FrameCnt := 0 to NumStftFramesM1 do
  begin
    rowBase := FrameCnt * NumMelBins;
    FrameStart := FrameCnt * csWhisperHop - (csWhisperNFFT div 2);
    // The 30 s zero-padding tail produces all-zero frames whose mel rows
    // are exactly log10(mel_floor) - skip their O(bins*taps) DFT.
    //
    // Wave is zero from nCopy on by construction, so a frame starting at or
    // after nCopy is all-zero without reading a single tap: its in-range taps
    // sit in the zero tail, and the only frame indices that can run past the
    // end reflect to >= NumSamples-41, which is itself past nCopy (FrameStart
    // <= NumSamples-360 bounds nCopy there). Frames with a negative start
    // reflect into the head of the waveform, so those still need the scan.
    if FrameStart >= 0 then
      AllZero := FrameStart > LastNZ
    else
    begin
      AllZero := true;
      for TapCnt := 0 to NFFTM1 do
        if WaveAt(FrameStart + TapCnt) <> 0.0 then
        begin
          AllZero := false;
          break;
        end;
    end;
    if AllZero then
    begin
      for MelCnt := 0 to NumMelBinsM1 do
        LogMel[rowBase + MelCnt] := logFloor;
    end
    else
    begin
      // Build the windowed frame ONCE; every bin reuses it (rule #5/#11 -
      // ~200x fewer WaveAt calls than windowing inside the bin loop). Whether
      // the frame needs reflection is fixed for the whole tap loop, so the test
      // is unswitched out of it (#20): an interior frame indexes Wave through a
      // carried offset with no call and no bounds test (#12).
      if (FrameStart >= 0) and (FrameStart + NFFTM1 <= NumSamplesM1) then
      begin
        SrcIdx := FrameStart;
        for TapCnt := 0 to NFFTM1 do
        begin
          FrameBuf[TapCnt] := Wave[SrcIdx] * Window[TapCnt];
          Inc(SrcIdx);
        end;
      end
      else
        for TapCnt := 0 to NFFTM1 do
          FrameBuf[TapCnt] := WaveAt(FrameStart + TapCnt) * Window[TapCnt];
      RealFramePowerSpectrum(FrameBuf, csWhisperNFFT, NumBins, DftN1, DftN2,
        CosTab, SinTab, DftScrRe, DftScrIm, Power);
      for MelCnt := 0 to NumMelBinsM1 do
      begin
        Acc := 0.0;
        twBase := MelCnt * NumBins;         // mel-major filter bank row base
        BinHi := MelBinHi[MelCnt];
        for BinCnt := MelBinLo[MelCnt] to BinHi do
          Acc := Acc + FilterBank[twBase + BinCnt] * Power[BinCnt];
        if Acc < csWhisperMelFloor then Acc := csWhisperMelFloor;
        LogMel[rowBase + MelCnt] := Ln(Acc) * invLn10;
      end;
    end;
    for MelCnt := 0 to NumMelBinsM1 do
    begin
      V := LogMel[rowBase + MelCnt];
      if V > MaxLog then MaxLog := V;
    end;
  end;

  // ---- global max-8 clamp + (x + 4) / 4 ----
  Mel.ReSize(NumFrames, 1, NumMelBins);
  MaxLogM8 := MaxLog - 8.0;   // clamp floor, invariant across the whole nest (#5)
  for FrameCnt := 0 to NumFramesM1 do
  begin
    rowBase := FrameCnt * NumMelBins;
    for MelCnt := 0 to NumMelBinsM1 do
    begin
      idx := rowBase + MelCnt;   // one index for LogMel read + Mel write (#4)
      V := LogMel[idx];
      if V < MaxLogM8 then V := MaxLogM8;
      Mel.FData[idx] := (V + 4.0) * 0.25;
    end;
  end;
end;

procedure WhisperLogMelFromWavFile(const FileName: string; Mel: TNNetVolume;
  NumMelBins: integer = 80; NumFrames: integer = 3000;
  Resample: boolean = True);
var
  Samples: TNNetVolume;
  SampleRate: integer;
begin
  Samples := TNNetVolume.Create;
  try
    if Resample then
      SampleRate := LoadWavResampledToVolume(FileName, Samples,
        csWhisperSampleRate)
    else
      SampleRate := LoadWav16ToVolume(FileName, Samples);
    if SampleRate <> csWhisperSampleRate then
      raise Exception.Create('WhisperLogMelFromWavFile: ' + FileName +
        ' is sampled at ' + IntToStr(SampleRate) + ' Hz - Whisper needs ' +
        '16000 Hz mono (pass Resample=True, or convert first, e.g. ' +
        'ffmpeg -i in.wav -ar 16000 -ac 1 out.wav).');
    ComputeWhisperLogMel(Samples, Mel, NumMelBins, NumFrames);
  finally
    Samples.Free;
  end;
end;

procedure BuildChromaFilterBank(Filt: TNNetVolume;
  SampleRate, NFFT, NumChroma: integer);
var
  NumBins, NumKept, c, b, NumChromaM1, NumBinsM1, NumKeptM1: integer;
  NumBinsM2: integer;
  Freq, Octave, StuttgartOver16, NumChroma2, Center, HalfWidth, FreqBin0: double;
  FreqBins: array of double;     // NFFT (the 0-Hz bin + NFFT-1 real bins)
  BinsWidth: array of double;    // NFFT
  Raw: array of double;          // (NumChroma x NFFT) before normalization
  ColNorm, Diff, Val, W, Tmp: double;
  RollBy, idx, SrcBase, DstBase: integer;
begin
  // chroma_filter_bank(tuning=0, power=2, weighting=(5,2), start_at_c=True),
  // transformers.audio_utils. The filter bank has one column per FREQ BIN of
  // the full NFFT spectrum (NFFT entries: a synthetic 0-Hz bin prepended to the
  // NFFT-1 bins of linspace(0,sr,NFFT,endpoint=False)[1:]); the final result is
  // sliced to the first NFFT div 2 + 1 one-sided bins.
  NumBins := NFFT;                 // freq_bins length after the 0-Hz prepend
  NumKept := (NFFT shr 1) + 1;     // one-sided bins kept (#15: div 2 -> shr 1)
  NumChromaM1 := NumChroma - 1;
  NumBinsM1 := NumBins - 1;
  NumKeptM1 := NumKept - 1;
  StuttgartOver16 := 440.0 / 16.0; // stuttgart_pitch (tuning 0) / 16

  // HF freq_bins = concatenate([fb0], NumChroma*octave(linspace[1:])): slot 0 is
  // the synthetic 0-Hz bin = fb(at freq index 1) - 1.5*NumChroma; slot i (>=1)
  // = NumChroma*octave(freq index i), freq index i = sr*i/NFFT.
  SetLength(FreqBins, NumBins);
  for b := 1 to NumBinsM1 do
  begin
    Freq := SampleRate * (b / NFFT);  // linspace(0,sr,NFFT,endpoint=False)[b]
    Octave := Ln(Freq / StuttgartOver16) / Ln(2.0);
    FreqBins[b] := NumChroma * Octave;
  end;
  FreqBin0 := FreqBins[1] - 1.5 * NumChroma;
  FreqBins[0] := FreqBin0;

  // bins_width = concatenate([max(diff(freq_bins),1.0), [1]])
  SetLength(BinsWidth, NumBins);
  NumBinsM2 := NumBinsM1 - 1;
  for b := 0 to NumBinsM2 do
  begin
    Diff := FreqBins[b + 1] - FreqBins[b];
    if Diff < 1.0 then Diff := 1.0;
    BinsWidth[b] := Diff;
  end;
  BinsWidth[NumBinsM1] := 1.0;

  NumChroma2 := Round(NumChroma / 2.0);

  // chroma_filters[c][b] = exp(-0.5 * (2*D/binwidth[b])^2) where
  //   D = ((freq_bins[b] - c + NumChroma2 + 10*NumChroma) mod NumChroma)
  //       - NumChroma2
  SetLength(Raw, NumChroma * NumBins);
  for c := 0 to NumChromaM1 do
    for b := 0 to NumBinsM1 do
    begin
      Val := FreqBins[b] - c;
      Val := Val + NumChroma2 + 10 * NumChroma;
      // python float remainder (result has sign of divisor; here divisor > 0)
      Val := Val - NumChroma * Floor(Val / NumChroma);
      Val := Val - NumChroma2;
      W := 2.0 * Val / BinsWidth[b];
      Raw[c * NumBins + b] := Exp(-0.5 * W * W);
    end;

  // normalize each COLUMN by its L2 norm (power=2)
  for b := 0 to NumBinsM1 do
  begin
    ColNorm := 0.0;
    idx := b;
    for c := 0 to NumChromaM1 do
    begin
      Val := Raw[idx];             // read once, squared (#4)
      ColNorm := ColNorm + Val * Val;
      Inc(idx, NumBins);           // c * NumBins + b, carried (#6)
    end;
    ColNorm := Sqrt(ColNorm);
    if ColNorm > 0.0 then
    begin
      Tmp := 1.0 / ColNorm;        // one divide, NumChroma multiplies (#21)
      idx := b;
      for c := 0 to NumChromaM1 do
      begin
        Raw[idx] := Raw[idx] * Tmp;
        Inc(idx, NumBins);
      end;
    end;
  end;

  // Gaussian frequency weighting: *= exp(-0.5*((freq_bins/NumChroma - 5)/2)^2)
  Center := 5.0;
  HalfWidth := 2.0;
  for b := 0 to NumBinsM1 do
  begin
    Tmp := (FreqBins[b] / NumChroma - Center) / HalfWidth;
    W := Exp(-0.5 * Tmp * Tmp);
    for c := 0 to NumChromaM1 do
      Raw[c * NumBins + b] := Raw[c * NumBins + b] * W;
  end;

  // start_at_c_chroma: roll rows by -3*(NumChroma div 12) along the chroma axis
  RollBy := 3 * (NumChroma div 12);   // shift UP by RollBy (np.roll(-RollBy))
  Filt.ReSize(NumChroma, 1, NumKept);
  // The roll is a pure row permutation and the slice a prefix, so the rolled
  // rows go straight into Filt - no intermediate copy of the whole bank.
  for c := 0 to NumChromaM1 do
  begin
    SrcBase := ((c + RollBy) mod NumChroma) * NumBins;   // per-row, hoisted (#11)
    DstBase := c * NumKept;
    for b := 0 to NumKeptM1 do
      Filt.FData[DstBase + b] := Raw[SrcBase + b];
  end;
end;

procedure ComputeMusicgenMelodyChroma(Samples: TNNetVolume; Chroma: TNNetVolume;
  SampleRate: integer = 32000; NFFT: integer = 16384; Hop: integer = 4096;
  NumChroma: integer = 12);
var
  NumSamplesIn, NumSamples, PadLeft, NumFrames, NumBins: integer;
  NumSamplesM1, NFFTM1, NumBinsM1, NumChromaM1, NumFramesM1: integer;
  Window: array of double;        // periodic hann
  WinNorm: double;                // sqrt(sum(window^2))
  Filt: TNNetVolume;
  Re, Im: array of double;        // FFT scratch (NFFT)
  FftPlan: TRealFFTPlan;          // length-NFFT real-input plan (any NFFT)
  Power: array of double;         // one frame's power spectrum (NumBins)
  RawChroma: array of double;     // (NumFrames x NumChroma)
  FrameStart, FrameCnt, TapCnt, BinCnt, ChCnt, SrcIdx, ArgMax: integer;
  rowBase, fBase: integer;
  Acc, MaxVal, V, WinNormInv: double;

  // reflect pad indexing (np pad mode 'reflect' = torch center pad): mirror
  // WITHOUT repeating the edge sample. Single bounce suffices (PadLeft < len).
  function WaveAt(Idx: integer): double;
  begin
    if Idx < 0 then Idx := -Idx;
    if Idx >= NumSamplesIn then Idx := 2 * NumSamplesIn - 2 - Idx;
    if Idx < 0 then Idx := 0;
    if Idx >= NumSamplesIn then Idx := NumSamplesIn - 1;
    Result := Samples.FData[Idx];
  end;

begin
  if NFFT < 2 then
    raise Exception.Create('ComputeMusicgenMelodyChroma: NFFT must be >= 2.');
  NumSamplesIn := Samples.Size;
  // The feature extractor pads a too-short waveform to NFFT with zeros first
  // (centered). Mirror that by treating Samples as already >= NFFT here: in
  // practice the reference melody is longer than NFFT. If shorter, the reflect
  // pad below still produces a valid (if degenerate) spectrogram.
  if NumSamplesIn < 1 then
    raise Exception.Create('ComputeMusicgenMelodyChroma: empty waveform.');
  NFFTM1 := NFFT - 1;
  NumBins := (NFFT shr 1) + 1; // #15: div 2 -> shr 1
  NumBinsM1 := NumBins - 1;
  NumChromaM1 := NumChroma - 1;
  // center=True: torch reflect-pads NFFT div 2 on each side, then frames hop by
  // Hop. Frame count = 1 + NumSamplesIn div Hop.
  PadLeft := NFFT shr 1; // #15: div 2 -> shr 1
  NumFrames := 1 + NumSamplesIn div Hop;
  NumFramesM1 := NumFrames - 1;
  NumSamples := NumSamplesIn;
  NumSamplesM1 := NumSamples - 1;

  // periodic hann window + its L2 energy (the torchaudio normalized=True norm)
  SetLength(Window, NFFT);
  WinNorm := 0.0;
  for TapCnt := 0 to NFFTM1 do
  begin
    Window[TapCnt] := 0.5 - 0.5 * Cos(2.0 * Pi * TapCnt / NFFT);
    WinNorm := WinNorm + Window[TapCnt] * Window[TapCnt];
  end;
  WinNorm := Sqrt(WinNorm);
  if WinNorm <= 0.0 then WinNorm := 1.0;
  WinNormInv := 1.0 / WinNorm;   // fold the two per-bin divides into a multiply (#5)

  Filt := TNNetVolume.Create;
  SetLength(Re, NFFT);
  SetLength(Im, NFFT);
  SetLength(Power, NumBins);
  SetLength(RawChroma, NumFrames * NumChroma);
  // Built once for the whole call (preprocessing, not a Compute path).
  RealFFTPlanInit(FftPlan, NFFT);
  try
    BuildChromaFilterBank(Filt, SampleRate, NFFT, NumChroma);

    for FrameCnt := 0 to NumFramesM1 do
    begin
      // frame center at FrameCnt*Hop in the centered (padded) signal -> start at
      // FrameCnt*Hop - PadLeft in the ORIGINAL signal.
      FrameStart := FrameCnt * Hop - PadLeft;
      rowBase := FrameCnt * NumChroma;      // RawChroma row base (rule #4)
      // Whether this frame needs reflection is fixed for the whole tap loop, so
      // the test is unswitched out of it (#20); the interior case then walks
      // Samples through a carried offset (#12).
      if (FrameStart >= 0) and (FrameStart + NFFTM1 <= NumSamplesM1) then
      begin
        SrcIdx := FrameStart;
        for TapCnt := 0 to NFFTM1 do
        begin
          Re[TapCnt] := Samples.FData[SrcIdx] * Window[TapCnt];
          Inc(SrcIdx);
        end;
      end
      else
        for TapCnt := 0 to NFFTM1 do
          Re[TapCnt] := WaveAt(FrameStart + TapCnt) * Window[TapCnt];
      RealFFTForward(FftPlan, Re, Re, Im);
      // one-sided power spectrum, normalized by the window L2 energy
      for BinCnt := 0 to NumBinsM1 do
      begin
        V := Re[BinCnt] * WinNormInv;
        Acc := Im[BinCnt] * WinNormInv;
        Power[BinCnt] := V * V + Acc * Acc;
      end;
      // raw_chroma[c] = sum_b Filt[c][b] * Power[b]. The inf-norm normalize is
      // monotonic, so the ARGMAX is unchanged by it and the one-hot only needs
      // the dominant chroma index -- track it in this same pass (strict '>' keeps
      // the FIRST index that attains the max, matching a from-index-0 argmax).
      ArgMax := 0;
      MaxVal := -1e30;
      for ChCnt := 0 to NumChromaM1 do
      begin
        fBase := ChCnt * NumBins;           // filter row base (rule #6)
        // Single filter row against the Double power spectrum: the staged
        // mixed-precision dot avoids the cvtss2sd false dependency chain.
        Acc := DotProductSD(@Filt.FData[fBase], @Power[0], NumBins);
        if Acc > MaxVal then
        begin
          MaxVal := Acc;
          ArgMax := ChCnt;
        end;
      end;
      // Only the argmax cell is ever non-zero and SetLength zero-fills the
      // whole array, so the row needs exactly one store.
      RawChroma[rowBase + ArgMax] := 1.0;
    end;

    Chroma.ReSize(NumFrames, 1, NumChroma);
    for FrameCnt := 0 to NumFramesM1 do
    begin
      rowBase := FrameCnt * NumChroma;
      for ChCnt := 0 to NumChromaM1 do
        Chroma.FData[rowBase + ChCnt] := RawChroma[rowBase + ChCnt];
    end;
  finally
    Filt.Free;
    SetLength(Re, 0); SetLength(Im, 0); SetLength(Power, 0);
    SetLength(RawChroma, 0); SetLength(Window, 0);
  end;
end;

{ TNNetInverseSTFT }

constructor TNNetInverseSTFT.Create(NFFT, HopLength: integer);
var
  TapCnt, NFFTM1: integer;
  angStep, ang: double;
const
  // Below this a non-power-of-two NFFT runs the direct inverse DFT: Bluestein's
  // three padded FFTs cost more than NFFT*NumBins there (measured crossover ~64-100).
  csISTFTMinBluesteinNFFT = 64;
begin
  inherited Create();
  if NFFT < 2 then
    raise Exception.Create('ISTFTOverlapAdd: NFFT must be >= 2.');
  if HopLength < 1 then
    raise Exception.Create('ISTFTOverlapAdd: HopLength must be >= 1.');
  FNFFT := NFFT;
  FHopLength := HopLength;
  FBinCount := (NFFT shr 1) + 1; // #15: div 2 -> shr 1
  NFFTM1 := NFFT - 1;
  FRe := TNNetVolume.Create();
  FIm := TNNetVolume.Create();

  // ---- periodic hann synthesis window (matches the forward analysis) ----
  // The squared window (COLA envelope contribution) is the same for every frame.
  SetLength(FWindow, NFFT);
  SetLength(FWindowSquared, NFFT);
  for TapCnt := 0 to NFFTM1 do
  begin
    FWindow[TapCnt] := 0.5 - 0.5 * Cos(2.0 * Pi * TapCnt / NFFT);
    FWindowSquared[TapCnt] := FWindow[TapCnt] * FWindow[TapCnt];
  end;

  // With FUseFFT the per-frame O(NFFT*NumBins) inverse DFT becomes one real
  // inverse FFT. Stored Im = +sum x*sin, so the spectrum it inverts is Re - i*Im.
  FUseFFT := ((NFFT and NFFTM1) = 0) or (NFFT >= csISTFTMinBluesteinNFFT);
  if FUseFFT then
  begin
    SetLength(FFftRe, NFFT);
    SetLength(FFftIm, NFFT);
    RealFFTPlanInit(FFftPlan, NFFT);
  end
  else
  begin
    // ---- direct inverse-rDFT twiddle tables (same cos/sin convention as forward) ----
    // x[t] = (1/NFFT) * ( Re[0]
    //        + 2*sum_{k=1..NumBins-1}( Re[k]*cos + Im[k]*sin )  [k=NFFT/2 halved]
    //        ). The Im sign matches the forward SinTab (stored Im = +sum x*sin),
    // so feeding a forward STFT computed with this file's tables back in inverts.
    // cos/sin(2*pi*k*t/NFFT) depends only on (k*t) mod NFFT, so ONE fundamental
    // table of NFFT entries replaces the (NumBins x NFFT) product table.
    SetLength(FCosTab, NFFT);
    SetLength(FSinTab, NFFT);
    angStep := 2.0 * Pi / NFFT;
    for TapCnt := 0 to NFFTM1 do
    begin
      ang := angStep * TapCnt;
      FCosTab[TapCnt] := Cos(ang);
      FSinTab[TapCnt] := Sin(ang);
    end;
  end;
end;

destructor TNNetInverseSTFT.Destroy();
begin
  FIm.Free;
  FRe.Free;
  inherited Destroy();
end;

function TNNetInverseSTFT.OverlapAdd(Re, Im: TNNetVolume): integer;
var
  NumFrames, NumBins, TransformLength, OutLen: integer;
  NFFTM1, NumBinsM1, NumFramesM1: integer;
  FrameCnt, BinCnt, TapCnt, OutIdx, FrameStart: integer;
  frameBase, twPos, reIdx, NumBins4, topPos: integer;
  tw0, tw1, tw2, tw3: integer;
  invNFFT: double;
  Acc0, Acc1, Acc2, Acc3, SelfConj, Sample, WinTap: double;
  ReVal0, ReVal1, ReVal2, ReVal3: double;
  ImVal0, ImVal1, ImVal2, ImVal3: double;
begin
  TransformLength := FNFFT;
  NumBins := FBinCount;
  NFFTM1 := TransformLength - 1;
  NumBinsM1 := NumBins - 1;
  invNFFT := 1.0 / TransformLength;   // per-sample 1/NFFT scale, invariant over the nest (#5)
  if (Re.Depth <> NumBins) or (Im.Depth <> NumBins) then
    raise Exception.Create('ISTFTOverlapAdd: Re/Im Depth must be NFFT div 2 + 1.');
  NumFrames := Re.SizeX;
  if Im.SizeX <> NumFrames then
    raise Exception.Create('ISTFTOverlapAdd: Re and Im must have the same frame count.');
  if NumFrames < 1 then
    raise Exception.Create('ISTFTOverlapAdd: at least one frame is required.');

  // Every bin carries weight 2 except bin 0 and, when NFFT is even, the top
  // bin: those two are self-conjugate and carry weight 1. Rather than a
  // per-element weight load, the bin loop below sums the whole range unweighted,
  // doubles it, and subtracts the single-count bins back out once per sample.
  NumBins4 := NumBins and (not 3);

  OutLen := TransformLength + (NumFrames - 1) * FHopLength;
  NumFramesM1 := NumFrames - 1;
  if Length(FAccSig) < OutLen then
  begin
    SetLength(FAccSig, OutLen);
    SetLength(FAccEnv, OutLen);
  end;
  FillChar(FAccSig[0], OutLen * csDoubleSize, 0);
  FillChar(FAccEnv[0], OutLen * csDoubleSize, 0);

  for FrameCnt := 0 to NumFramesM1 do
  begin
    FrameStart := FrameCnt * FHopLength;
    frameBase := FrameCnt * NumBins;      // Re/Im row base (invariant over nest)
    if FUseFFT then
    begin
      for BinCnt := 0 to NumBinsM1 do
      begin
        FFftRe[BinCnt] := Re.FData[frameBase + BinCnt];
        FFftIm[BinCnt] := -Im.FData[frameBase + BinCnt];
      end;
      RealFFTInverse(FFftPlan, FFftRe, FFftIm, FFftRe);
      for TapCnt := 0 to NFFTM1 do
      begin
        Sample := FFftRe[TapCnt];
        OutIdx := FrameStart + TapCnt;
        FAccSig[OutIdx] := FAccSig[OutIdx] + Sample * FWindow[TapCnt];
        FAccEnv[OutIdx] := FAccEnv[OutIdx] + FWindowSquared[TapCnt];
      end;
      continue;
    end;
    for TapCnt := 0 to NFFTM1 do
    begin
      // inverse real DFT of this frame at sample TapCnt.
      // twPos carries (BinCnt*TapCnt) mod NFFT (rule #6). The step is TapCnt
      // <= NFFT-1 and twPos < NFFT before each step, so twPos + TapCnt < 2*NFFT
      // and a single conditional subtract performs the reduction.
      // Four bins run per iteration into four accumulators, each Single read
      // going to its own Double local: reusing one local compiles to
      // `cvtss2sd mem,%xmm` writing ONE scratch register, and cvtss2sd
      // preserves that register's upper half, so consecutive conversions
      // falsely depend on each other. With the weight-2 factor pulled out of
      // the body as well the inner loop measures 3.88 -> 3.09 cycles/element,
      // 1.26x (both variants in one binary, rdtscp, min of 80 interleaved
      // rounds, taskset-pinned).
      Acc0 := 0.0; Acc1 := 0.0; Acc2 := 0.0; Acc3 := 0.0;
      twPos := 0;
      BinCnt := 0;
      reIdx := frameBase;               // one index for Re and Im (#4)
      while BinCnt < NumBins4 do
      begin
        tw0 := twPos;
        tw1 := tw0 + TapCnt; if tw1 >= TransformLength then Dec(tw1, TransformLength);
        tw2 := tw1 + TapCnt; if tw2 >= TransformLength then Dec(tw2, TransformLength);
        tw3 := tw2 + TapCnt; if tw3 >= TransformLength then Dec(tw3, TransformLength);
        twPos := tw3 + TapCnt; if twPos >= TransformLength then Dec(twPos, TransformLength);
        ReVal0 := Re.FData[reIdx];     ImVal0 := Im.FData[reIdx];
        ReVal1 := Re.FData[reIdx + 1]; ImVal1 := Im.FData[reIdx + 1];
        ReVal2 := Re.FData[reIdx + 2]; ImVal2 := Im.FData[reIdx + 2];
        ReVal3 := Re.FData[reIdx + 3]; ImVal3 := Im.FData[reIdx + 3];
        Acc0 := Acc0 + ReVal0 * FCosTab[tw0] + ImVal0 * FSinTab[tw0];
        Acc1 := Acc1 + ReVal1 * FCosTab[tw1] + ImVal1 * FSinTab[tw1];
        Acc2 := Acc2 + ReVal2 * FCosTab[tw2] + ImVal2 * FSinTab[tw2];
        Acc3 := Acc3 + ReVal3 * FCosTab[tw3] + ImVal3 * FSinTab[tw3];
        Inc(BinCnt, 4);
        Inc(reIdx, 4);
      end;
      while BinCnt < NumBins do
      begin
        ReVal0 := Re.FData[reIdx];
        ImVal0 := Im.FData[reIdx];
        Acc0 := Acc0 + ReVal0 * FCosTab[twPos] + ImVal0 * FSinTab[twPos];
        Inc(twPos, TapCnt);
        if twPos >= TransformLength then Dec(twPos, TransformLength);
        Inc(BinCnt);
        Inc(reIdx);
      end;
      // Bin 0 (twiddle index 0) and, on even NFFT, the top bin were counted
      // twice by the unweighted sum above; take one copy of each back out.
      ReVal0 := Re.FData[frameBase];
      ImVal0 := Im.FData[frameBase];
      SelfConj := ReVal0 * FCosTab[0] + ImVal0 * FSinTab[0];
      if (TransformLength and 1) = 0 then
      begin
        topPos := integer((Int64(NumBinsM1) * TapCnt) mod TransformLength);
        ReVal0 := Re.FData[frameBase + NumBinsM1];
        ImVal0 := Im.FData[frameBase + NumBinsM1];
        SelfConj := SelfConj + ReVal0 * FCosTab[topPos] + ImVal0 * FSinTab[topPos];
      end;
      Sample := (2.0 * (((Acc0 + Acc1) + (Acc2 + Acc3))) - SelfConj) * invNFFT;
      WinTap := FWindow[TapCnt];
      OutIdx := FrameStart + TapCnt;
      FAccSig[OutIdx] := FAccSig[OutIdx] + Sample * WinTap;
      FAccEnv[OutIdx] := FAccEnv[OutIdx] + FWindowSquared[TapCnt];
    end;
  end;
  Result := OutLen;
end;

procedure TNNetInverseSTFT.NormalizeInto(Wave: TNNetVolume;
  FirstSample, SampleCount: integer);
var
  SamplePos, MaxSamplePos, AccPos: integer;
const
  csEnvEps = 1e-12;               // divide-by-zero guard for the COLA envelope
begin
  Wave.ReSize(SampleCount, 1, 1);
  MaxSamplePos := SampleCount - 1;
  AccPos := FirstSample;
  for SamplePos := 0 to MaxSamplePos do
  begin
    if FAccEnv[AccPos] > csEnvEps then
      Wave.FData[SamplePos] := FAccSig[AccPos] / FAccEnv[AccPos]
    else
      Wave.FData[SamplePos] := 0.0;
    Inc(AccPos);
  end;
end;

procedure TNNetInverseSTFT.TransformReIm(Re, Im, Wave: TNNetVolume);
var
  OutLen: integer;
begin
  OutLen := OverlapAdd(Re, Im);
  NormalizeInto(Wave, 0, OutLen);
end;

procedure TNNetInverseSTFT.TransformCenteredMagnitudePhase(Magnitude, Phase,
  Wave: TNNetVolume);
var
  ElementPos, MaxElementPos, TrimCount, WaveLength: integer;
  SinPhase, CosPhase: TNeuralFloat;
begin
  if (Magnitude.SizeX <> Phase.SizeX) or (Magnitude.Depth <> Phase.Depth) or
     (Magnitude.SizeY <> 1) or (Phase.SizeY <> 1) then
    raise Exception.Create('ISTFTCenteredMagnitudePhase: Magnitude and Phase ' +
      'must both be (frames, 1, bins).');
  FRe.ReSize(Magnitude.SizeX, 1, Magnitude.Depth);
  FIm.ReSize(Magnitude.SizeX, 1, Magnitude.Depth);
  MaxElementPos := Magnitude.Size - 1;
  for ElementPos := 0 to MaxElementPos do
  begin
    pcr_sincosf(Phase.FData[ElementPos], SinPhase, CosPhase);
    FRe.FData[ElementPos] := Magnitude.FData[ElementPos] * CosPhase;
    // OverlapAdd takes the negated imaginary part.
    FIm.FData[ElementPos] := -Magnitude.FData[ElementPos] * SinPhase;
  end;
  TrimCount := FNFFT div 2;
  WaveLength := OverlapAdd(FRe, FIm) - 2 * TrimCount;
  if WaveLength < 1 then
    raise Exception.Create('ISTFTCenteredMagnitudePhase: ' +
      IntToStr(Magnitude.SizeX) + ' frames leave no sample after the trim.');
  NormalizeInto(Wave, TrimCount, WaveLength);
end;

procedure ISTFTOverlapAddReIm(Re, Im, Wave: TNNetVolume;
  NFFT: integer; HopLength: integer);
var
  InverseSTFT: TNNetInverseSTFT;
begin
  InverseSTFT := TNNetInverseSTFT.Create(NFFT, HopLength);
  try
    InverseSTFT.TransformReIm(Re, Im, Wave);
  finally
    InverseSTFT.Free;
  end;
end;

procedure ISTFTOverlapAdd(Mag, Phase, Wave: TNNetVolume;
  NFFT: integer; HopLength: integer);
var
  Re, Im: TNNetVolume;
  Idx: integer;
  MagSizeM1: integer;
  M, P, SinP, CosP: TNeuralFloat;
begin
  if (Mag.SizeX <> Phase.SizeX) or (Mag.Depth <> Phase.Depth) then
    raise Exception.Create('ISTFTOverlapAdd: Mag and Phase must have the same shape.');
  Re := TNNetVolume.Create(Mag.SizeX, 1, Mag.Depth);
  Im := TNNetVolume.Create(Mag.SizeX, 1, Mag.Depth);
  try
    // Re[k] = Mag*cos(Phase), Im[k] = Mag*sin(Phase) - the forward table
    // convention (stored Im = +sum x*sin), so the round-trip is exact.
    MagSizeM1 := Mag.Size - 1;
    for Idx := 0 to MagSizeM1 do
    begin
      M := Mag.FData[Idx];
      P := Phase.FData[Idx];
      // Both sin and cos at one argument: one shared range reduction (#16).
      pcr_sincosf(P, SinP, CosP);
      Re.FData[Idx] := M * CosP;
      Im.FData[Idx] := M * SinP;
    end;
    ISTFTOverlapAddReIm(Re, Im, Wave, NFFT, HopLength);
  finally
    Re.Free;
    Im.Free;
  end;
end;

procedure ISTFTCenteredMagnitudePhase(Magnitude, Phase, Wave: TNNetVolume;
  NFFT: integer; HopLength: integer);
var
  InverseSTFT: TNNetInverseSTFT;
begin
  InverseSTFT := TNNetInverseSTFT.Create(NFFT, HopLength);
  try
    InverseSTFT.TransformCenteredMagnitudePhase(Magnitude, Phase, Wave);
  finally
    InverseSTFT.Free;
  end;
end;

// fma(A, B, C) as torch's FMA-contracted kernels round it: A*B is exact in
// double, so only the final sum rounds (twice in rare ties: double, then single).
function FusedMulAddSingle(A, B, C: Single): Single;
  {$IFDEF Release} inline; {$ENDIF}
begin
  Result := Double(A) * Double(B) + Double(C);
end;

// torch's area_pixel_compute_source_index (align_corners=False, clamped at 0)
// as its FMA-contracted float kernel computes it.
function LinearSourceCoordinate(Scale: Single; DstIdx: integer): Single;
  {$IFDEF Release} inline; {$ENDIF}
begin
  Result := Double(Scale) * (Double(DstIdx) + 0.5) - 0.5;
  if Result < 0 then Result := 0;
end;

// torch's linear-interpolation neighbours of SrcCoord in a row of SourceCount
// values: indices Idx0/Idx1 and weights Weight0/Weight1 (float32, as torch).
procedure LinearSourceNeighbours(SrcCoord: Single; SourceCount: integer;
  out Idx0, Idx1: integer; out Weight0, Weight1: Single);
  {$IFDEF Release} inline; {$ENDIF}
begin
  Idx0 := Trunc(SrcCoord);
  if Idx0 > SourceCount - 1 then Idx0 := SourceCount - 1;
  Weight1 := SrcCoord - Idx0;
  if Weight1 < 0 then Weight1 := 0;
  if Weight1 > 1 then Weight1 := 1;
  Weight0 := 1 - Weight1;
  if Idx0 < SourceCount - 1 then Idx1 := Idx0 + 1 else Idx1 := Idx0;
end;

{ TNNetForwardSTFT }

const
  // Smallest NFFT where TFFTPlan (two frames per FFT) beat the direct DFT, measured
  // A/B; the AVX DotProduct moves both crossovers up. Bluestein pads to >= 2*NFFT-1.
  {$IFDEF AVXANY}
  csForwardSTFTMinRadix2NFFT = 128;
  csForwardSTFTMinBluesteinNFFT = 768;
  {$ELSE}
  csForwardSTFTMinRadix2NFFT = 32;
  csForwardSTFTMinBluesteinNFFT = 192;
  {$ENDIF}

constructor TNNetForwardSTFT.Create(NFFT, HopLength: integer);
var
  TapPos, MaxTapPos: integer;
begin
  inherited Create();
  if (NFFT < 2) or (HopLength < 1) then
    raise Exception.Create('TNNetForwardSTFT: NFFT must be >= 2 and ' +
      'HopLength >= 1.');
  FNFFT := NFFT;
  FHopLength := HopLength;
  FBinCount := NFFT div 2 + 1;
  FPadding := NFFT div 2;
  SetLength(FBinRe, 2 * FBinCount);
  SetLength(FBinIm, 2 * FBinCount);
  SetLength(FWindow, NFFT);
  MaxTapPos := NFFT - 1;
  for TapPos := 0 to MaxTapPos do
    FWindow[TapPos] := 0.5 - 0.5 * Cos(2.0 * Pi * TapPos / NFFT);
  if IsPowerOfTwo(NFFT) then SetUseFFT(NFFT >= csForwardSTFTMinRadix2NFFT)
  else SetUseFFT(NFFT >= csForwardSTFTMinBluesteinNFFT);
end;

procedure TNNetForwardSTFT.SetUseFFT(Value: boolean);
var
  BinPos, TapPos, MaxBinPos, MaxTapPos, TableIdx, TwiddleIdx: integer;
  WindowValue, Angle: double;
begin
  FUseFFT := Value;
  if Value then
  begin
    if Length(FFftRe) = 0 then
    begin
      SetLength(FFftRe, FNFFT);
      SetLength(FFftIm, FNFFT);
      FFTPlanInit(FFftPlan, FNFFT);
      RealFFTPlanInit(FRealFftPlan, FNFFT);
    end;
    exit;
  end;
  if Length(FWindowedCos) > 0 then exit;
  SetLength(FWindowedCos, FBinCount * FNFFT);
  SetLength(FWindowedNegSin, FBinCount * FNFFT);
  SetLength(FEdgeFrame, FNFFT);
  MaxBinPos := FBinCount - 1;
  MaxTapPos := FNFFT - 1;
  TableIdx := 0;
  for BinPos := 0 to MaxBinPos do
  begin
    TwiddleIdx := 0;
    for TapPos := 0 to MaxTapPos do
    begin
      WindowValue := FWindow[TapPos];
      Angle := 2.0 * Pi * TwiddleIdx / FNFFT;
      FWindowedCos[TableIdx] := WindowValue * Cos(Angle);
      // The DC and Nyquist rows have no imaginary part: exact zeros.
      if (TwiddleIdx = 0) or (2 * TwiddleIdx = FNFFT) then
        FWindowedNegSin[TableIdx] := 0
      else
        FWindowedNegSin[TableIdx] := -WindowValue * Sin(Angle);
      Inc(TableIdx);
      Inc(TwiddleIdx, BinPos);
      if TwiddleIdx >= FNFFT then Dec(TwiddleIdx, FNFFT);
    end;
  end;
end;

function TNNetForwardSTFT.FrameCount(SampleCount: integer): integer;
begin
  Result := 1 + (SampleCount + 2 * FPadding - FNFFT) div FHopLength;
end;

procedure TNNetForwardSTFT.CheckWave(Wave: TNNetVolume);
begin
  // torch's reflect pad needs more samples than the pad.
  if Wave.Size <= FPadding then
    raise Exception.Create('TNNetForwardSTFT: ' + IntToStr(Wave.Size) +
      ' samples; the reflect pad needs more than ' + IntToStr(FPadding) + '.');
end;

procedure TNNetForwardSTFT.ComputeFrameBins(Wave: TNNetVolume;
  FrameIdx: integer; RePtr, ImPtr: TNeuralFloatArrPtr);
var
  FrameStart, SampleCount, TapPos, MaxTapPos, SampleIdx, BinPos, MaxBinPos,
    RowOffset: integer;
  FramePtr: TNeuralFloatArrPtr;
begin
  SampleCount := Wave.Size;
  FrameStart := FrameIdx * FHopLength - FPadding;
  if (FrameStart >= 0) and (FrameStart + FNFFT <= SampleCount) then
    FramePtr := TNeuralFloatArrPtr(@Wave.FData[FrameStart])
  else
  begin
    // Reflect padding (np.pad 'reflect', the edge sample not repeated).
    MaxTapPos := FNFFT - 1;
    for TapPos := 0 to MaxTapPos do
    begin
      SampleIdx := FrameStart + TapPos;
      if SampleIdx < 0 then SampleIdx := -SampleIdx;
      if SampleIdx >= SampleCount then
        SampleIdx := 2 * SampleCount - 2 - SampleIdx;
      FEdgeFrame[TapPos] := Wave.FData[SampleIdx];
    end;
    FramePtr := TNeuralFloatArrPtr(@FEdgeFrame[0]);
  end;
  MaxBinPos := FBinCount - 1;
  RowOffset := 0;
  for BinPos := 0 to MaxBinPos do
  begin
    RePtr^[BinPos] := TNNetVolume.DotProduct(FramePtr,
      TNeuralFloatArrPtr(@FWindowedCos[RowOffset]), FNFFT);
    ImPtr^[BinPos] := TNNetVolume.DotProduct(FramePtr,
      TNeuralFloatArrPtr(@FWindowedNegSin[RowOffset]), FNFFT);
    Inc(RowOffset, FNFFT);
  end;
  // +0, not -0: angle() of a negative real bin is then +pi, as in torch.
  ImPtr^[0] := 0;
  if (FNFFT and 1) = 0 then ImPtr^[MaxBinPos] := 0;
end;

procedure TNNetForwardSTFT.LoadWindowedFrame(Wave: TNNetVolume;
  FrameIdx: integer; var Dst: array of double);
var
  FrameStart, SampleCount, TapPos, MaxTapPos, SampleIdx: integer;
begin
  SampleCount := Wave.Size;
  FrameStart := FrameIdx * FHopLength - FPadding;
  MaxTapPos := FNFFT - 1;
  if (FrameStart >= 0) and (FrameStart + FNFFT <= SampleCount) then
  begin
    for TapPos := 0 to MaxTapPos do
      Dst[TapPos] := FWindow[TapPos] * Wave.FData[FrameStart + TapPos];
  end
  else
  begin
    // Reflect padding (np.pad 'reflect', the edge sample not repeated).
    for TapPos := 0 to MaxTapPos do
    begin
      SampleIdx := FrameStart + TapPos;
      if SampleIdx < 0 then SampleIdx := -SampleIdx;
      if SampleIdx >= SampleCount then
        SampleIdx := 2 * SampleCount - 2 - SampleIdx;
      Dst[TapPos] := FWindow[TapPos] * Wave.FData[SampleIdx];
    end;
  end;
end;

procedure TNNetForwardSTFT.ComputeFramePairBins(Wave: TNNetVolume;
  FrameIdx: integer; HasSecond: boolean;
  ReAPtr, ImAPtr, ReBPtr, ImBPtr: TNeuralFloatArrPtr);
var
  BinPos, MaxBinPos, MirrorBin: integer;
  ZRe, ZIm, MirrorRe, MirrorIm: double;
begin
  LoadWindowedFrame(Wave, FrameIdx, FFftRe);
  if HasSecond then
  begin
    LoadWindowedFrame(Wave, FrameIdx + 1, FFftIm);
    FFTPlanExecute(FFftPlan, FFftRe, FFftIm, false);
  end
  else
    RealFFTForward(FRealFftPlan, FFftRe, FFftRe, FFftIm);
  MaxBinPos := FBinCount - 1;
  if HasSecond then
  begin
    // z = a + i*b: A_k = (Z_k + conj Z_{N-k}) / 2, B_k = (Z_k - conj Z_{N-k}) / 2i.
    ReAPtr^[0] := FFftRe[0];
    ReBPtr^[0] := FFftIm[0];
    MirrorBin := FNFFT - 1;
    for BinPos := 1 to MaxBinPos do
    begin
      ZRe := FFftRe[BinPos];
      ZIm := FFftIm[BinPos];
      MirrorRe := FFftRe[MirrorBin];
      MirrorIm := FFftIm[MirrorBin];
      ReAPtr^[BinPos] := 0.5 * (ZRe + MirrorRe);
      ImAPtr^[BinPos] := 0.5 * (ZIm - MirrorIm);
      ReBPtr^[BinPos] := 0.5 * (ZIm + MirrorIm);
      ImBPtr^[BinPos] := 0.5 * (MirrorRe - ZRe);
      Dec(MirrorBin);
    end;
    ImBPtr^[0] := 0;
    if (FNFFT and 1) = 0 then ImBPtr^[MaxBinPos] := 0;
  end
  else
  begin
    for BinPos := 0 to MaxBinPos do
    begin
      ReAPtr^[BinPos] := FFftRe[BinPos];
      ImAPtr^[BinPos] := FFftIm[BinPos];
    end;
  end;
  // +0, not -0: angle() of a negative real bin is then +pi, as in torch.
  ImAPtr^[0] := 0;
  if (FNFFT and 1) = 0 then ImAPtr^[MaxBinPos] := 0;
end;

procedure TNNetForwardSTFT.Transform(Wave, Re, Im: TNNetVolume);
var
  FramePos, MaxFramePos, RowOffset: integer;
  ReAPtr, ImAPtr: TNeuralFloatArrPtr;
begin
  CheckWave(Wave);
  MaxFramePos := FrameCount(Wave.Size) - 1;
  Re.ReSize(MaxFramePos + 1, 1, FBinCount);
  Im.ReSize(MaxFramePos + 1, 1, FBinCount);
  RowOffset := 0;
  if FUseFFT then
  begin
    FramePos := 0;
    while FramePos <= MaxFramePos do
    begin
      ReAPtr := TNeuralFloatArrPtr(@Re.FData[RowOffset]);
      ImAPtr := TNeuralFloatArrPtr(@Im.FData[RowOffset]);
      if FramePos < MaxFramePos then
        ComputeFramePairBins(Wave, FramePos, true, ReAPtr, ImAPtr,
          TNeuralFloatArrPtr(@Re.FData[RowOffset + FBinCount]),
          TNeuralFloatArrPtr(@Im.FData[RowOffset + FBinCount]))
      else
        ComputeFramePairBins(Wave, FramePos, false, ReAPtr, ImAPtr, ReAPtr, ImAPtr);
      Inc(FramePos, 2);
      Inc(RowOffset, 2 * FBinCount);
    end;
    exit;
  end;
  for FramePos := 0 to MaxFramePos do
  begin
    ComputeFrameBins(Wave, FramePos, TNeuralFloatArrPtr(@Re.FData[RowOffset]),
      TNeuralFloatArrPtr(@Im.FData[RowOffset]));
    Inc(RowOffset, FBinCount);
  end;
end;

procedure TNNetForwardSTFT.TransformToMagnitudePhase(Wave,
  MagnitudePhase: TNNetVolume);
var
  FramePos, MaxFramePos, BinPos, MaxBinPos, RowOffset, PairFrameCount,
    PairFramePos, MaxPairFramePos, BinOffset: integer;
  BinRe, BinIm: Single;
begin
  CheckWave(Wave);
  MaxFramePos := FrameCount(Wave.Size) - 1;
  MaxBinPos := FBinCount - 1;
  MagnitudePhase.ReSize(MaxFramePos + 1, 1, 2 * FBinCount);
  RowOffset := 0;
  FramePos := 0;
  while FramePos <= MaxFramePos do
  begin
    if FUseFFT then
    begin
      if FramePos < MaxFramePos then PairFrameCount := 2 else PairFrameCount := 1;
      ComputeFramePairBins(Wave, FramePos, PairFrameCount = 2,
        TNeuralFloatArrPtr(@FBinRe[0]), TNeuralFloatArrPtr(@FBinIm[0]),
        TNeuralFloatArrPtr(@FBinRe[FBinCount]), TNeuralFloatArrPtr(@FBinIm[FBinCount]));
    end
    else
    begin
      PairFrameCount := 1;
      ComputeFrameBins(Wave, FramePos, TNeuralFloatArrPtr(@FBinRe[0]),
        TNeuralFloatArrPtr(@FBinIm[0]));
    end;
    MaxPairFramePos := PairFrameCount - 1;
    BinOffset := 0;
    for PairFramePos := 0 to MaxPairFramePos do
    begin
      for BinPos := 0 to MaxBinPos do
      begin
        BinRe := FBinRe[BinOffset + BinPos];
        BinIm := FBinIm[BinOffset + BinPos];
        MagnitudePhase.FData[RowOffset + BinPos] :=
          Sqrt(BinRe * BinRe + BinIm * BinIm);
        MagnitudePhase.FData[RowOffset + FBinCount + BinPos] :=
          pcr_atan2f(BinIm, BinRe);
      end;
      Inc(BinOffset, FBinCount);
      Inc(RowOffset, 2 * FBinCount);
    end;
    Inc(FramePos, PairFrameCount);
  end;
end;

{ TNNetSteadyNoiseReducer }

const
  // A level is measured over this many segments (about 80 ms) around a frame.
  csNoiseLevelSegments = 8;
  // Context on each side of a block, in segments: 2 * NFFT.
  csNoiseContextSegments = 8;
  // Power is averaged over 2 * reach + 1 frames and frequencies: less makes the noise warble.
  csNoiseFrameReach = 2;
  csNoiseBinReach = 1;

constructor TNNetSteadyNoiseReducer.Create(SampleRate, ChannelCount: integer);
const
  csWindowSeconds = 0.04;
  csBlockSeconds = 10;
var
  ChannelPos: integer;
begin
  inherited Create();
  if (SampleRate < 1000) or (ChannelCount < 1) then
    raise Exception.Create('TNNetSteadyNoiseReducer: SampleRate must be >= 1000' +
      ' and ChannelCount >= 1.');
  FNFFT := 32;
  while FNFFT < csWindowSeconds * SampleRate do FNFFT := FNFFT * 2;
  FHopLength := FNFFT div 4;
  FBlockSegmentCount := Ceil(csBlockSeconds * SampleRate / FHopLength);
  FChannelCount := ChannelCount;
  FForwardSTFT := TNNetForwardSTFT.Create(FNFFT, FHopLength);
  FInverseSTFT := TNNetInverseSTFT.Create(FNFFT, FHopLength);
  FPower := TNNetVolume.Create();
  FGain := TNNetVolume.Create();
  FWave := TNNetVolume.Create();
  SetLength(FBlock, ChannelCount);
  SetLength(FRe, ChannelCount);
  SetLength(FIm, ChannelCount);
  SetLength(FNoisePower, ChannelCount);
  for ChannelPos := 0 to ChannelCount - 1 do
  begin
    FBlock[ChannelPos] := TNNetVolume.Create();
    FRe[ChannelPos] := TNNetVolume.Create();
    FIm[ChannelPos] := TNNetVolume.Create();
  end;
end;

destructor TNNetSteadyNoiseReducer.Destroy();
var
  ChannelPos: integer;
begin
  for ChannelPos := 0 to High(FBlock) do
  begin
    FBlock[ChannelPos].Free;
    FRe[ChannelPos].Free;
    FIm[ChannelPos].Free;
  end;
  FWave.Free;
  FGain.Free;
  FPower.Free;
  FInverseSTFT.Free;
  FForwardSTFT.Free;
  inherited Destroy();
end;

function TNNetSteadyNoiseReducer.MinSampleCount(): integer;
begin
  Result := csNoiseLevelSegments * FHopLength;
end;

procedure TNNetSteadyNoiseReducer.DoStep(IsListening: boolean; Fraction: double);
begin
  if Assigned(FOnStep) then FOnStep(IsListening, Fraction);
end;

procedure TNNetSteadyNoiseReducer.ReadBlock(FirstSample, SampleCount: integer);
var
  ChannelPos: integer;
begin
  for ChannelPos := 0 to FChannelCount - 1 do
    FBlock[ChannelPos].ReSize(SampleCount, 1, 1);
  FOnRead(FirstSample, SampleCount, FBlock);
end;

procedure TNNetSteadyNoiseReducer.AddSegmentSums(var Sums: TSegmentSums;
  FirstSegment: integer);
var
  ChannelPos, SegmentPos, SamplePos, FirstSample: integer;
  Sample, Sum, SumSqr: double;
begin
  for ChannelPos := 0 to FChannelCount - 1 do
    for SegmentPos := 0 to FBlock[ChannelPos].Size div FHopLength - 1 do
    begin
      Sum := 0;
      SumSqr := 0;
      FirstSample := SegmentPos * FHopLength;
      for SamplePos := FirstSample to FirstSample + FHopLength - 1 do
      begin
        Sample := FBlock[ChannelPos].FData[SamplePos];
        Sum := Sum + Sample;
        SumSqr := SumSqr + Sample * Sample;
      end;
      Sums[ChannelPos][FirstSegment + SegmentPos].Sum := Sum;
      Sums[ChannelPos][FirstSegment + SegmentPos].SumSqr := SumSqr;
    end;
end;

function TNNetSteadyNoiseReducer.HasSilenceAround(const Sums: TSegmentSums;
  FramePos: integer): boolean;
const
  csDigitalSilencePower = 1e-9;   // -90 dBFS
var
  ChannelPos, SegmentPos: integer;
  SegmentPower: double;
begin
  Result := false;
  for SegmentPos := FramePos - csNoiseLevelSegments div 2 to
    FramePos + csNoiseLevelSegments div 2 - 1 do
  begin
    SegmentPower := 0;
    for ChannelPos := 0 to FChannelCount - 1 do
      with Sums[ChannelPos][SegmentPos] do
        SegmentPower := SegmentPower + SumSqr / FHopLength - Sqr(Sum / FHopLength);
    if SegmentPower < csDigitalSilencePower * FChannelCount then Exit(true);
  end;
end;

function TNNetSteadyNoiseReducer.LevelAround(const Sums: TSegmentSums;
  FramePos: integer): double;
var
  ChannelPos, SegmentPos: integer;
  TotalSum, TotalSumSqr: double;
begin
  Result := 0;
  for ChannelPos := 0 to FChannelCount - 1 do
  begin
    TotalSum := 0;
    TotalSumSqr := 0;
    for SegmentPos := FramePos - csNoiseLevelSegments div 2 to
      FramePos + csNoiseLevelSegments div 2 - 1 do
    begin
      TotalSum := TotalSum + Sums[ChannelPos][SegmentPos].Sum;
      TotalSumSqr := TotalSumSqr + Sums[ChannelPos][SegmentPos].SumSqr;
    end;
    Result := Result + TotalSumSqr / MinSampleCount() -
      Sqr(TotalSum / MinSampleCount());
  end;
  Result := Result / FChannelCount;
end;

procedure TNNetSteadyNoiseReducer.FindNoiseFrames(const Sums: TSegmentSums);
const
  // The noise lies within 1 dB of the quietest level that 4% of the moments hold steadily (fades
  // and dips between syllables do not), or, without one in the quietest 15%, of the 2% level.
  csQuietFraction = 0.02;
  csSteadyFraction = 0.04;
  csSearchedFraction = 0.15;
  csNoiseRange = 1.2589;
  // A clear pause: a steady quiet level, and 5% of the moments are 6 dB louder.
  csLoudFraction = 0.95;
  csClearlyLouder = 4;
  // A steady moment has the same level this many segments before and after.
  csSteadyReach = csNoiseLevelSegments div 2;
var
  Levels: TNeuralFloatDynArr;
  // SteadyBefore[N]: the steady ones of the N quietest moments.
  Frames, Order, SteadyBefore: array of integer;
  FramePos, LevelPos, LevelCount, NoiseCount, RangeEnd,
    SteadyCount, BestSteadyCount: integer;
  Level, QuietLevel: double;
  HasSteadyLevel: boolean;

  function IsSteady(MomentPos: integer): boolean;
  begin
    Result := (MomentPos >= csSteadyReach) and
      (MomentPos + csSteadyReach < LevelCount) and
      (Frames[MomentPos + csSteadyReach] - Frames[MomentPos - csSteadyReach] =
      2 * csSteadyReach) and
      (Max(Levels[MomentPos - csSteadyReach], Levels[MomentPos + csSteadyReach]) <=
      Levels[MomentPos] * csNoiseRange) and
      (Min(Levels[MomentPos - csSteadyReach], Levels[MomentPos + csSteadyReach]) >=
      Levels[MomentPos] / csNoiseRange);
  end;

begin
  SetLength(Levels, FSegmentCount);
  SetLength(Frames, FSegmentCount);
  LevelCount := 0;
  for FramePos := csNoiseLevelSegments div 2 to
    FSegmentCount - csNoiseLevelSegments div 2 do
  begin
    if HasSilenceAround(Sums, FramePos) then continue;
    Levels[LevelCount] := LevelAround(Sums, FramePos);
    Frames[LevelCount] := FramePos;
    Inc(LevelCount);
  end;
  FNoiseFrames := nil;
  FHasQuietPart := false;
  if LevelCount = 0 then exit;
  SetLength(Order, LevelCount);
  for LevelPos := 0 to LevelCount - 1 do Order[LevelPos] := LevelPos;
  QuickSortOrderByDist(Order, Levels, 0, LevelCount - 1);
  SetLength(SteadyBefore, LevelCount + 1);
  SteadyBefore[0] := 0;
  for LevelPos := 0 to LevelCount - 1 do
    SteadyBefore[LevelPos + 1] := SteadyBefore[LevelPos] +
      Ord(IsSteady(Order[LevelPos]));
  QuietLevel := Levels[Order[Trunc(csQuietFraction * LevelCount)]];
  HasSteadyLevel := false;
  BestSteadyCount := Ceil(csSteadyFraction * LevelCount) - 1;
  RangeEnd := 0;
  for LevelPos := 0 to Trunc(csSearchedFraction * LevelCount) do
  begin
    Level := Levels[Order[LevelPos]];
    if HasSteadyLevel and (Level > QuietLevel * csNoiseRange) then break;
    while (RangeEnd < LevelCount) and
      (Levels[Order[RangeEnd]] <= Level * csNoiseRange) do Inc(RangeEnd);
    SteadyCount := SteadyBefore[RangeEnd] - SteadyBefore[LevelPos];
    if SteadyCount > BestSteadyCount then
    begin
      BestSteadyCount := SteadyCount;
      QuietLevel := Level;
      HasSteadyLevel := true;
    end;
  end;
  SetLength(FNoiseFrames, LevelCount);
  NoiseCount := 0;
  for LevelPos := 0 to LevelCount - 1 do
    if (Levels[LevelPos] <= QuietLevel * csNoiseRange) and
      (Levels[LevelPos] >= QuietLevel / csNoiseRange) then
    begin
      FNoiseFrames[NoiseCount] := Frames[LevelPos];
      Inc(NoiseCount);
    end;
  SetLength(FNoiseFrames, NoiseCount);
  FHasQuietPart := HasSteadyLevel and
    (Levels[Order[Trunc(csLoudFraction * LevelCount)]] >=
    csClearlyLouder * QuietLevel);
end;

function TNNetSteadyNoiseReducer.NoiseDb(const Sums: TSegmentSums): double;
var
  NoisePos: integer;
  PowerSum: double;
begin
  PowerSum := 0;
  for NoisePos := 0 to High(FNoiseFrames) do
    PowerSum := PowerSum + LevelAround(Sums, FNoiseFrames[NoisePos]);
  if PowerSum <= 0 then Exit(NegInfinity);
  Result := 10 * Log10(PowerSum / Length(FNoiseFrames));
end;

procedure TNNetSteadyNoiseReducer.ComputePower(Channel: integer);
var
  ElementPos: integer;
begin
  FPower.ReSize(FRe[Channel]);
  for ElementPos := 0 to FPower.Size - 1 do
    FPower.FData[ElementPos] := Sqr(FRe[Channel].FData[ElementPos]) +
      Sqr(FIm[Channel].FData[ElementPos]);
end;

// Values summed over the csNoiseBinReach neighbours on each side, times Scale / their count.
procedure SmoothOverBins(Values, Smoothed: TNeuralFloatArrPtr; BinCount: integer;
  Scale: TNeuralFloat);
var
  BinPos, NeighbourPos, FirstNeighbour, LastNeighbour: integer;
  Sum: TNeuralFloat;
begin
  for BinPos := 0 to BinCount - 1 do
  begin
    FirstNeighbour := Max(0, BinPos - csNoiseBinReach);
    LastNeighbour := Min(BinCount - 1, BinPos + csNoiseBinReach);
    Sum := 0;
    for NeighbourPos := FirstNeighbour to LastNeighbour do
      Sum := Sum + Values^[NeighbourPos];
    Smoothed^[BinPos] := Sum * Scale / (LastNeighbour - FirstNeighbour + 1);
  end;
end;

procedure TNNetSteadyNoiseReducer.MeasureNoise();
const
  csPadFrames = 2;   // NFFT / 2: frames this far from an edge need no reflected samples
var
  PowerSums: array of TNNetVolume;
  ChannelPos, RunStart, RunLength, FramePos, SegmentsSinceStep: integer;
begin
  SetLength(PowerSums, FChannelCount);
  try
    for ChannelPos := 0 to FChannelCount - 1 do
    begin
      PowerSums[ChannelPos] := TNNetVolume.Create(1, 1, FForwardSTFT.BinCount);
      PowerSums[ChannelPos].Fill(0);
    end;
    RunStart := 0;
    SegmentsSinceStep := 0;
    while RunStart < Length(FNoiseFrames) do
    begin
      RunLength := 1;
      while (RunStart + RunLength < Length(FNoiseFrames)) and
        (RunLength < FBlockSegmentCount) and
        (FNoiseFrames[RunStart + RunLength] = FNoiseFrames[RunStart] + RunLength) do
        Inc(RunLength);
      ReadBlock((FNoiseFrames[RunStart] - csPadFrames) * FHopLength,
        (RunLength - 1 + 2 * csPadFrames) * FHopLength);
      for ChannelPos := 0 to FChannelCount - 1 do
      begin
        FForwardSTFT.Transform(FBlock[ChannelPos], FRe[ChannelPos], FIm[ChannelPos]);
        ComputePower(ChannelPos);
        for FramePos := csPadFrames to csPadFrames + RunLength - 1 do
          PowerSums[ChannelPos].Add(PowerSums[ChannelPos].DataPtr,
            FPower.GetRawPtr(FramePos, 0, 0), FForwardSTFT.BinCount);
      end;
      Inc(RunStart, RunLength);
      Inc(SegmentsSinceStep, RunLength + 2 * csPadFrames);
      if SegmentsSinceStep >= FBlockSegmentCount then
      begin
        SegmentsSinceStep := 0;
        DoStep(true, 0.5 + 0.5 * RunStart / Length(FNoiseFrames));
      end;
    end;
    for ChannelPos := 0 to FChannelCount - 1 do
    begin
      SetLength(FNoisePower[ChannelPos], FForwardSTFT.BinCount);
      SmoothOverBins(PowerSums[ChannelPos].DataPtr,
        TNeuralFloatArrPtr(@FNoisePower[ChannelPos][0]), FForwardSTFT.BinCount,
        1 / Length(FNoiseFrames));
    end;
  finally
    for ChannelPos := 0 to High(PowerSums) do PowerSums[ChannelPos].Free;
  end;
end;

procedure TNNetSteadyNoiseReducer.Listen(SampleCount: integer);
var
  Sums: TSegmentSums;
  FirstSegment: integer;
begin
  if SampleCount < MinSampleCount() then
    raise Exception.Create('TNNetSteadyNoiseReducer: ' + IntToStr(SampleCount) +
      ' samples; at least ' + IntToStr(MinSampleCount()) + ' are needed.');
  FSampleCount := SampleCount;
  FSegmentCount := SampleCount div FHopLength;
  FNoiseBeforeDb := NegInfinity;
  FNoiseAfterDb := NegInfinity;
  SetLength(Sums, FChannelCount, FSegmentCount);
  FirstSegment := 0;
  while FirstSegment < FSegmentCount do
  begin
    DoStep(true, 0.5 * FirstSegment / FSegmentCount);
    ReadBlock(FirstSegment * FHopLength, Min(FBlockSegmentCount,
      FSegmentCount - FirstSegment) * FHopLength);
    AddSegmentSums(Sums, FirstSegment);
    Inc(FirstSegment, FBlockSegmentCount);
  end;
  FindNoiseFrames(Sums);
  FIsSilent := Length(FNoiseFrames) = 0;
  if FIsSilent then exit;
  FNoiseBeforeDb := NoiseDb(Sums);
  MeasureNoise();
end;

procedure TNNetSteadyNoiseReducer.ComputeGain(FloorGain,
  NoiseWeight: TNeuralFloat);
var
  ChannelPos, FramePos, MaxFramePos, BinPos, BinCount, FirstNeighbour,
    LastNeighbour, NeighbourPos: integer;
  FrameSum, Smoothed: TNNetVolume;
  GainRow: TNeuralFloatArrPtr;
  NoisePart: TNeuralFloat;
begin
  FGain.ReSize(FRe[0]);
  FGain.Fill(FloorGain);
  BinCount := FForwardSTFT.BinCount;
  MaxFramePos := FGain.SizeX - 1;
  FrameSum := TNNetVolume.Create(1, 1, BinCount);
  Smoothed := TNNetVolume.Create(1, 1, BinCount);
  try
    for ChannelPos := 0 to FChannelCount - 1 do
    begin
      ComputePower(ChannelPos);
      for FramePos := 0 to MaxFramePos do
      begin
        FirstNeighbour := Max(0, FramePos - csNoiseFrameReach);
        LastNeighbour := Min(MaxFramePos, FramePos + csNoiseFrameReach);
        FrameSum.Fill(0);
        for NeighbourPos := FirstNeighbour to LastNeighbour do
          FrameSum.Add(FrameSum.DataPtr, FPower.GetRawPtr(NeighbourPos, 0, 0), BinCount);
        SmoothOverBins(FrameSum.DataPtr, Smoothed.DataPtr, BinCount,
          1 / (LastNeighbour - FirstNeighbour + 1));
        GainRow := FGain.GetRawPtr(FramePos, 0, 0);
        for BinPos := 0 to BinCount - 1 do
        begin
          NoisePart := NoiseWeight * FNoisePower[ChannelPos][BinPos];
          // Compared before the division: near digital silence the quotient would overflow.
          if NoisePart < (1 - GainRow^[BinPos]) * Smoothed.FData[BinPos] then
            GainRow^[BinPos] := 1 - NoisePart / Smoothed.FData[BinPos];
        end;
      end;
    end;
  finally
    Smoothed.Free;
    FrameSum.Free;
  end;
end;

procedure TNNetSteadyNoiseReducer.Reduce(FloorDb, NoiseWeight: double);
var
  Sums: TSegmentSums;
  FirstSegment, FirstSample, EndSample, FirstRead, EndRead, ChannelPos: integer;
begin
  if FIsSilent or (Length(FNoiseFrames) = 0) then
    raise Exception.Create('TNNetSteadyNoiseReducer: Reduce needs a Listen that' +
      ' found a sound.');
  SetLength(Sums, FChannelCount, FSegmentCount);
  FirstSegment := 0;
  while FirstSegment * FHopLength < FSampleCount do
  begin
    DoStep(false, FirstSegment / (FSegmentCount + 1));
    FirstSample := FirstSegment * FHopLength;
    EndSample := Min(FSampleCount, FirstSample + FBlockSegmentCount * FHopLength);
    FirstRead := Max(0, FirstSample - csNoiseContextSegments * FHopLength);
    EndRead := Min(FSampleCount, EndSample + csNoiseContextSegments * FHopLength);
    ReadBlock(FirstRead, EndRead - FirstRead);
    for ChannelPos := 0 to FChannelCount - 1 do
      FForwardSTFT.Transform(FBlock[ChannelPos], FRe[ChannelPos], FIm[ChannelPos]);
    ComputeGain(Power(10, FloorDb / 20), NoiseWeight);
    for ChannelPos := 0 to FChannelCount - 1 do
    begin
      FRe[ChannelPos].Mul(FGain);
      FIm[ChannelPos].Mul(FGain);
      // The inverse takes the negated imaginary part.
      FIm[ChannelPos].Mul(-1);
      FInverseSTFT.TransformReIm(FRe[ChannelPos], FIm[ChannelPos], FWave);
      FBlock[ChannelPos].ReSize(EndSample - FirstSample, 1, 1);
      // The wave starts NFFT div 2 samples early.
      Move(FWave.FData[FNFFT div 2 + FirstSample - FirstRead],
        FBlock[ChannelPos].FData[0], (EndSample - FirstSample) * csNeuralFloatSize);
    end;
    AddSegmentSums(Sums, FirstSegment);
    FOnWrite(FirstSample, EndSample - FirstSample, FBlock);
    Inc(FirstSegment, FBlockSegmentCount);
  end;
  FNoiseAfterDb := NoiseDb(Sums);
end;

procedure TNNetSteadyNoiseReducer.Reduce(Strength: TNNetNoiseReductionStrength);
begin
  Reduce(csNoiseReductionFloorDb[Strength], csNoiseReductionNoiseWeight[Strength]);
end;

{ TNNetHarmonicSource }

constructor TNNetHarmonicSource.Create(SampleRate, UpsampleScale,
  HarmonicCount: integer; SineAmp: TNeuralFloat; NoiseStd: TNeuralFloat;
  VoicedThreshold: TNeuralFloat);
begin
  inherited Create();
  if (SampleRate < 1) or (UpsampleScale < 1) or (HarmonicCount < 1) then
    raise Exception.Create('TNNetHarmonicSource: SampleRate, UpsampleScale ' +
      'and HarmonicCount must be >= 1.');
  FSampleRate := SampleRate;
  FUpsampleScale := UpsampleScale;
  FHarmonicCount := HarmonicCount;
  FSineAmp := SineAmp;
  FNoiseStd := NoiseStd;
  FVoicedThreshold := VoicedThreshold;
  SetLength(FMergeWeights, HarmonicCount);
  SetLength(FInitialCycles, HarmonicCount);
  SetLength(FCycleSums, HarmonicCount);
  FGaussianSource := TNNetVolume.Create(1, 1, 1);
  FNoiseSeed := 1;
end;

destructor TNNetHarmonicSource.Destroy();
begin
  FGaussianSource.Free;
  inherited Destroy();
end;

procedure TNNetHarmonicSource.SetMergeWeights(
  const Weights: array of TNeuralFloat; Bias: TNeuralFloat);
var
  HarmonicPos: integer;
begin
  if Length(Weights) <> FHarmonicCount then
    raise Exception.Create('TNNetHarmonicSource: ' + IntToStr(Length(Weights)) +
      ' merge weights for ' + IntToStr(FHarmonicCount) + ' harmonics.');
  for HarmonicPos := 0 to FHarmonicCount - 1 do
    FMergeWeights[HarmonicPos] := Weights[HarmonicPos];
  FMergeBias := Bias;
end;

function TNNetHarmonicSource.SampleCount(FrameCount: integer): integer;
begin
  Result := FrameCount * FUpsampleScale;
end;

function TNNetHarmonicSource.NearestFrame(SampleIdx, FrameCount: integer;
  NearestScale: Single): integer;
var
  SampleAsSingle, SourceCoord: Single;
begin
  SampleAsSingle := SampleIdx;
  SourceCoord := SampleAsSingle * NearestScale;
  Result := Trunc(SourceCoord);
  if Result > FrameCount - 1 then Result := FrameCount - 1;
end;

function TNNetHarmonicSource.HarmonicCycles(F0: Single;
  Harmonic: integer): Single;
var
  HarmonicAsSingle, HarmonicF0, SampleRateAsSingle: Single;
begin
  HarmonicAsSingle := Harmonic;
  SampleRateAsSingle := FSampleRate;
  HarmonicF0 := F0 * HarmonicAsSingle;
  Result := HarmonicF0 / SampleRateAsSingle;
  // torch.remainder(x, 1): fmod (exact), then + 1 when negative.
  Result := Result - Int(Result);
  if Result < 0 then Result := Result + 1;
end;

procedure TNNetHarmonicSource.ComputeUpsampledF0AndVoicing(F0Frames,
  F0Upsampled, Voicing: TNNetVolume);
var
  FrameCount, SamplePos, MaxSamplePos: integer;
  NearestScale, F0: Single;
begin
  FrameCount := F0Frames.Size;
  MaxSamplePos := SampleCount(FrameCount) - 1;
  F0Upsampled.ReSize(MaxSamplePos + 1, 1, 1);
  Voicing.ReSize(MaxSamplePos + 1, 1, 1);
  NearestScale := Double(1) / FUpsampleScale;
  for SamplePos := 0 to MaxSamplePos do
  begin
    F0 := F0Frames.FData[NearestFrame(SamplePos, FrameCount, NearestScale)];
    F0Upsampled.FData[SamplePos] := F0;
    if F0 > FVoicedThreshold then Voicing.FData[SamplePos] := 1
    else Voicing.FData[SamplePos] := 0;
  end;
end;

procedure TNNetHarmonicSource.Compute(F0Frames, HarmonicSource: TNNetVolume);
var
  FrameCount, UpsampledCount, DownCount, HarmonicPos, MaxHarmonicPos,
    DownPos, MaxDownPos, SamplePos, MaxSamplePos, Idx0, Idx1, Row0, Row1,
    PhaseRow: integer;
  NearestScale, DownScale, UpScale, Weight0, Weight1, F0At0, F0At1,
    Cycles0, Cycles1, DownCycles, PiAsSingle, PhaseScale, Phase, Sine,
    SineAmp, Merged, F0, NoiseAmp, UnvoicedNoiseAmp, Excitation: Single;
  SavedRandSeed: cardinal;
begin
  FrameCount := F0Frames.Size;
  if FrameCount < 1 then
    raise Exception.Create('TNNetHarmonicSource.Compute: no F0 frames.');
  UpsampledCount := SampleCount(FrameCount);
  // torch: floor(size * scale_factor) in double, scale 1/UpsampleScale.
  DownCount := Floor(UpsampledCount * (Double(1) / FUpsampleScale));
  if Floor(DownCount * Double(FUpsampleScale)) <> UpsampledCount then
    raise Exception.Create('TNNetHarmonicSource.Compute: the phase of ' +
      IntToStr(DownCount) + ' frames does not upsample back to ' +
      IntToStr(UpsampledCount) + ' samples.');
  MaxHarmonicPos := FHarmonicCount - 1;
  if Length(FFramePhase) < DownCount * FHarmonicCount then
    SetLength(FFramePhase, DownCount * FHarmonicCount);
  HarmonicSource.ReSize(UpsampledCount, 1, 1);
  NearestScale := Double(1) / FUpsampleScale;
  // compute_scales_value: the coordinate scale is 1 / scale_factor.
  DownScale := Double(1) / (Double(1) / FUpsampleScale);
  UpScale := NearestScale;
  PiAsSingle := Pi;
  PhaseScale := FUpsampleScale;
  SineAmp := FSineAmp;
  UnvoicedNoiseAmp := FSineAmp / 3;
  SavedRandSeed := RandSeed;
  if FRandomNoise then
  begin
    RandSeed := FNoiseSeed;
    // rand_ini: none on the fundamental.
    FInitialCycles[0] := 0;
    for HarmonicPos := 1 to MaxHarmonicPos do
      FInitialCycles[HarmonicPos] := Random;
  end
  else
    for HarmonicPos := 0 to MaxHarmonicPos do
      FInitialCycles[HarmonicPos] := 0;
  try
    // rad_values linearly down-sampled by UpsampleScale, then the cumsum
    // (torch accumulates float32 cumsum in double) and phase * UpsampleScale.
    for HarmonicPos := 0 to MaxHarmonicPos do
      FCycleSums[HarmonicPos] := 0;
    MaxDownPos := DownCount - 1;
    PhaseRow := 0;
    for DownPos := 0 to MaxDownPos do
    begin
      LinearSourceNeighbours(LinearSourceCoordinate(DownScale, DownPos),
        UpsampledCount, Idx0, Idx1, Weight0, Weight1);
      F0At0 := F0Frames.FData[NearestFrame(Idx0, FrameCount, NearestScale)];
      F0At1 := F0Frames.FData[NearestFrame(Idx1, FrameCount, NearestScale)];
      for HarmonicPos := 0 to MaxHarmonicPos do
      begin
        Cycles0 := HarmonicCycles(F0At0, HarmonicPos + 1);
        Cycles1 := HarmonicCycles(F0At1, HarmonicPos + 1);
        if Idx0 = 0 then Cycles0 := Cycles0 + FInitialCycles[HarmonicPos];
        if Idx1 = 0 then Cycles1 := Cycles1 + FInitialCycles[HarmonicPos];
        DownCycles := FusedMulAddSingle(Cycles0, Weight0, Cycles1 * Weight1);
        FCycleSums[HarmonicPos] := FCycleSums[HarmonicPos] + DownCycles;
        Phase := FCycleSums[HarmonicPos];
        Phase := Phase * 2;
        Phase := Phase * PiAsSingle;
        FFramePhase[PhaseRow + HarmonicPos] := Phase * PhaseScale;
      end;
      Inc(PhaseRow, FHarmonicCount);
    end;
    // The phase linearly up-sampled back to every sample, sin, voicing,
    // noise, then Linear(HarmonicCount -> 1) and tanh.
    MaxSamplePos := UpsampledCount - 1;
    for SamplePos := 0 to MaxSamplePos do
    begin
      F0 := F0Frames.FData[NearestFrame(SamplePos, FrameCount, NearestScale)];
      Merged := 0;
      // Unvoiced: sines * uv is 0, so only the noise (at sine_amp / 3) is left.
      NoiseAmp := UnvoicedNoiseAmp;
      if F0 > FVoicedThreshold then
      begin
        LinearSourceNeighbours(LinearSourceCoordinate(UpScale, SamplePos),
          DownCount, Idx0, Idx1, Weight0, Weight1);
        Row0 := Idx0 * FHarmonicCount;
        Row1 := Idx1 * FHarmonicCount;
        for HarmonicPos := 0 to MaxHarmonicPos do
        begin
          Phase := FusedMulAddSingle(FFramePhase[Row0 + HarmonicPos], Weight0,
            FFramePhase[Row1 + HarmonicPos] * Weight1);
          Sine := pcr_sinf(Phase);
          Excitation := Sine * SineAmp;
          Merged := Merged + FMergeWeights[HarmonicPos] * Excitation;
        end;
        NoiseAmp := FNoiseStd;
      end;
      if FRandomNoise then
        for HarmonicPos := 0 to MaxHarmonicPos do
          Merged := Merged + FMergeWeights[HarmonicPos] *
            (NoiseAmp * FGaussianSource.RandomGaussianValue());
      HarmonicSource.FData[SamplePos] := pcr_tanhf(Merged + FMergeBias);
    end;
  finally
    if FRandomNoise then
    begin
      FNoiseSeed := RandSeed;
      RandSeed := SavedRandSeed;
    end;
  end;
end;

end.
