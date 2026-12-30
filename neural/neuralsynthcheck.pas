(*
neuralsynthcheck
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

// The check report of a Synth score in words (studio/check.py and measure.py), for
// agents that cannot listen: how the piece will sit under narration. One render
// (SynthRenderScore with OnTrackRendered and OnTrackStem) gives the audio and every
// track's sound before the master filter, measured on the render's threads; the
// measures of the whole piece then run on as many threads. The report holds loudness and its steadiness, peaks, the tempo
// heard, the loop's seam, the voice band's share, bass and highs, the key and each
// chord's fit, whether a lift lifts and a build builds, per-track shares, and the
// advice that names the score's keys (as JSON) with the edits that do it, and the mix's
// spectrogram as numbers (neuralsynthpicture draws it). An audio file is checked as the original
// checks one (SynthCheckAudio); a user's own recording gets its own figures only
// (SynthCheckRecording, not in the original). Limits and words are the original's; its narration demo is not
// ported (no voice recording).
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthcheck;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}
{$Q-}{$R-}
{$MINFPCONSTPREC 64}

interface

uses
  Classes, SysUtils, Math, neuralsynthdsp, neuralsynththeory, neuralsynthinstruments, neuralsynthscore,
  neuralsynthevents, neuralsynthrender, neuralthread;

type
  TSynthCheckLevel = (sclOk, sclNote, sclFix);

  { Advice that can be applied as it is (check.py Finding.edits): FixIndex, the line of Fixes it
    does; EditLabel; Ops, the edit operations (neuralsynthedit's) as compact JSON text. }
  // Coded by Claude (AI).
  TSynthCheckEdit = record
    FixIndex: integer;
    EditLabel, Ops: string;
  end;
  TSynthCheckEdits = array of TSynthCheckEdit;

  { One thing the check says: its Topic, Level, what was measured in words (Text), the
    changes that would help (Fixes, naming the score's keys) and those of them that are edits. }
  // Coded by Claude (AI).
  TSynthCheckFinding = record
    Topic: string;
    Level: TSynthCheckLevel;
    Text: string;
    Fixes: TStringArray;
    Edits: TSynthCheckEdits;
  end;

  { The mix's log-frequency spectrogram (check.py Frames.image): Rows x Columns dB values, row
    by row from the highest frequency down; a column every Hop samples. Empty for silence. }
  // Coded by Claude (AI).
  TSynthCheckSpectrogram = record
    Rows, Columns, Hop: integer;
    Db: TSynthSignal;
  end;

  { A section as measured: FirstBar 1-based, Start seconds, loudness (LUFS) and brightness
    (dB above 2 kHz); its halves when it has 2 bars or more; lift and build when it is one. }
  // Coded by Claude (AI).
  TSynthCheckSection = record
    Name, KeyName: string;
    FirstBar, Bars: integer;
    Start, Lufs, BrightDb: Double;
    HasHalves: boolean;
    FirstHalfLufs, SecondHalfLufs, BrighterDb: Double;
    HasLift: boolean;
    LiftDb, LiftBrighterDb: Double;
    HasBuild: boolean;
    BuildDb: Double;
  end;

  { A track's share of the power: all, voice range (300 Hz-3 kHz), bass (under 150 Hz),
    highs (above 5 kHz); its peak against the mix's (dB). }
  // Coded by Claude (AI).
  TSynthCheckTrack = record
    Name, InstrumentName: string;
    AllShare, VoiceShare, BassShare, HighsShare, PeakDb: Double;
  end;

  { The numbers of the report (check.py's facts; HasX: the fact is there). }
  // Coded by Claude (AI).
  TSynthCheckFacts = record
    Lufs, ShortTermP10, ShortTermP95, SteadinessDb, TruePeak, PeakToLoudnessDb: Double;
    HasTempoHeard: boolean;
    TempoHeard: Double;
    HasSeamRatio: boolean;
    SeamRatio: Double;
    VoiceShare, VoiceBarMaxDb, BassShare, HighsDb, HighsBarMaxDb: Double;
    KeyHeard: string;
    KeyFit, InKey: Double;
    HasInChordMin: boolean;
    InChordTrack, InChordWhere, InChordChord: string;
    InChordShare: Double;
    BarVoiceDb, BarLufs: TSynthSignal;
    Title, KeyName, TimeText: string;
    Tempo: Double;
    Bars: integer;
    // An audio file's own loudness (LUFS, NegInfinity: too short or silent) and runs at full scale.
    FileLufs: Double;
    HasClippedRuns: boolean;
    ClippedRuns: integer;
  end;

  { The check of a score: Name (its title, or the file's name), Seconds checked, Loop, the
    facts, sections, tracks and findings; RenderSeconds and TotalSeconds it took. }
  // Coded by Claude (AI).
  TSynthCheckReport = record
    Name: string;
    Seconds: Double;
    Loop: boolean;
    Facts: TSynthCheckFacts;
    Sections: array of TSynthCheckSection;
    Tracks: array of TSynthCheckTrack;
    Findings: array of TSynthCheckFinding;
    Spectrogram: TSynthCheckSpectrogram;
    RenderSeconds, TotalSeconds: Double;
    // An audio file's check (kind "audio": no sections, tracks, key or tempo of a score); Bar: samples
    // per bar, or per 2 s block of an audio file (check.py MusicCheck.bar).
    IsAudio: boolean;
    Bar: Int64;
    // SynthCheckRecording's: no findings, only the facts it names.
    IsRecording: boolean;
  end;

const
  csSynthCheckLevelNames: array[TSynthCheckLevel] of string = ('ok', 'note', 'fix');
  // The spectrogram's rows and their frequencies, top and bottom (check.py IMAGE_ROWS, IMAGE_HZ).
  csSynthSpectrogramRows = 200;
  csSynthSpectrogramTopHz = 16000.0;
  csSynthSpectrogramBottomHz = 30.0;
  // The level range a picture shows, dB of a frame's power at -28 LUFS (check.py IMAGE_DB).
  csSynthSpectrogramLowDb = -105.0;
  csSynthSpectrogramHighDb = -30.0;
  // Each bar's voice-range level must stay under this (check.py LIMITS["voice_bar_db"]).
  csSynthCheckVoiceBarLimitDb = -26.0;
  // An audio file is measured in blocks of this many seconds where a score has bars (check.py BLOCK_SECONDS).
  csSynthCheckBlockSeconds = 2.0;

{ Renders Score once (Options: bars, threads, progress) and checks it; Render: the audio of that
  render. With bars, the bars are measured as a one-shot of the sections they overlap. }
function SynthCheckScore(const Score: TSynthScore; const Options: TSynthRenderOptions;
  out Render: TSynthRender): TSynthCheckReport; overload;
// The same with frames every Hop samples (0: SynthCheckFrameHop of its length), as two pieces compared share one.
function SynthCheckScore(const Score: TSynthScore; const Options: TSynthRenderOptions; Hop: integer;
  out Render: TSynthRender): TSynthCheckReport; overload;
{ check.py check_music_audio: an audio file's Samples (1 or 2 channels at 48 kHz, any level) measured at -28 LUFS as
  a loop, named Name; Hop 0: SynthCheckFrameHop of its length; ThreadCount measures at once; OnProgress may be nil. }
function SynthCheckAudio(const Samples: TSynthChannels; const Name: string; Hop, ThreadCount: integer;
  const OnProgress: TSynthRenderProgressEvent): TSynthCheckReport;
{ The figures of a recording itself (1 or 2 channels; SampleStep: its quantization step; Samples becomes 48 kHz): Facts.FileLufs,
  TruePeak, ClippedRuns, the shares (NaN: nothing there), BarVoiceDb at -28 LUFS (nil without FileLufs). Silent: TruePeak -inf. }
function SynthCheckRecording(var Samples: TSynthChannels; SampleRate: integer; SampleStep: Double;
  const OnProgress: TSynthRenderProgressEvent): TSynthCheckReport;
{ Loudness (a mono recording plays on both sides) and true peak at its own rate, NegInfinity when it has none; leaves
  Samples at 48 kHz. OnProgress: a step per measure, StepsAfter more are the caller's (it returns False: raises). }
procedure SynthMeasureRecordingLevels(var Samples: TSynthChannels; SampleRate: integer; out LoudnessLufs, TruePeakDb: Double;
  const OnProgress: TSynthRenderProgressEvent; StepsAfter: integer = 0);
// Samples between frames for a piece of Seconds: 20 a second up to 80 s, then at most 1600 (check.py frame_hop).
function SynthCheckFrameHop(Seconds: Double): integer;
// 'fine under narration', 'fine under narration, N notes (...)' or 'needs work: N things to fix (...)'.
function SynthCheckVerdict(const Report: TSynthCheckReport): string;
// The report in plain words (check.py's music_check_text), lines joined by LineEnding.
function SynthCheckText(const Report: TSynthCheckReport): string;
{ Score cut to Bars for measuring (score_file.excerpt_score): the sections that overlap them (cut),
  their chords (cut), the tracks' parts there, bar 1 of the range as bar 1, no loop. }
function SynthExcerptScore(const Score: TSynthScore; const Bars: TSynthBarRange): TSynthScore;
// The step across a loop's end over its 99.9th-percentile sample step (check.py _seam; under 1: no click).
function SynthSeamRatio(const Channels: TSynthChannels): Double;
{ The tempo heard against the score's (check.py _tempo_words): the words, Level ok or note.
  HasHeard False: no steady beat; Written 0: the score gives none. }
function SynthTempoWords(HasHeard: boolean; Heard, Written: Double; out Level: TSynthCheckLevel): string;

implementation

uses
  fpjson, neuralsynthcatalogue, neuralsynthedit;

type
  TCheckBand = (cbBass, cbVoice, cbBright, cbHighs, cbAll);
  TChroma = array[0..11] of Double;

  { Per frame: its centre (sample), each band's power and, when asked, the spectrogram's column
    (check.py Frames; Image as TSynthCheckSpectrogram.Db). }
  // Coded by Claude (AI).
  TCheckFrames = record
    Centres: array of Int64;
    Bands: array[TCheckBand] of TSynthSignal;
    Image: TSynthSignal;
  end;

  // A chord as the per-chord key check sees it: its section and slot in the excerpt.
  // Coded by Claude (AI).
  TCheckChordSlot = record
    SectionPos, SlotPos: integer;
    Start, Stop: Int64;
  end;

  { The per-track measures gathered while the score renders (check.py _Stems). }
  // Coded by Claude (AI).
  TCheckStems = class
  public
    Score: TSynthScore;
    Hop: integer;
    Response: TSynthSignal;
    Slots: array of TCheckChordSlot;
    Frames: array of TCheckFrames;
    Peaks, Seams: TSynthSignal;
    IsPitched: array of boolean;
    Pitched: TSynthChannels;
    // Per track, per chord slot (pitched tracks only).
    ChordPower: array of array of TChroma;
    // A track's own measures (on the thread that rendered it; each track writes its own entries).
    procedure MeasureTrack(TrackPos: integer; const Channels: TSynthChannels; FirstPos, SampleCount: Int64);
    // A pitched track added to Pitched (calling thread, score order: the same sum on any thread count).
    procedure SumPitched(TrackPos: integer; const Channels: TSynthChannels; FirstPos, SampleCount: Int64);
  end;

  { The measures of the whole piece that do not depend on each other, run on several threads
    (TNeuralThreadList): each task takes the next number. }
  // Coded by Claude (AI).
  TCheckAnalysis = class
  public
    X, ChromaSource: TSynthChannels;
    Mono: TSynthSignal;
    Loop: boolean;
    Hop: integer;
    SectionFirsts, SectionEnds: array of Int64;
    // Results: the mix's frames, the K-weighted power per channel, the true peak per channel,
    // the tempo, the chroma of the pitched sound and of each section (HasSectionChroma: long enough).
    Frames: TCheckFrames;
    ChannelPower: TSynthChannels;
    ChannelPeaks: TSynthSignal;
    HasTempo: boolean;
    Tempo: Double;
    Profile: TChroma;
    SectionChroma: array of TChroma;
    HasSectionChroma: array of boolean;
    // Tasks taken, tasks finished (also by an exception); Cancelled <> 0: take no more.
    NextTask, DoneCount, Cancelled: LongInt;
    function TaskCount: integer;
    procedure RunTask(TaskPos: integer);
    procedure RunTasks(Index, ThreadCount: integer);
  end;

  // A track's name and its share of a band (check.py _top).
  // Coded by Claude (AI).
  TTrackShare = record
    TrackPos: integer;
    Share: Double;
  end;
  TTrackShares = array of TTrackShare;

  // A finding's advice as it is built: its lines and the edits among them (check.py's Fix lines).
  // Coded by Claude (AI).
  TCheckAdvice = record
    Fixes: TStringArray;
    Edits: TSynthCheckEdits;
  end;

  // A section's rows as _analyse keeps them, with the score section it measures.
  // Coded by Claude (AI).
  TSectionSpan = record
    Name: string;
    FirstBar, Bars: integer;
    Key: TSynthKey;
  end;

const
  csBandLow: array[TCheckBand] of Double = (20.0, 300.0, 2000.0, 5000.0, 20.0);
  csBandHigh: array[TCheckBand] of Double = (150.0, 3000.0, 20000.0, 20000.0, 20000.0);
  csFrameSize = 4096;
  // The limits (check.py LIMITS).
  csLimitSteadinessDb = 8.0;
  csLimitPlrDb = 19.0;
  csLimitSeamRatio = 1.0;
  csLimitVoiceBarDb = csSynthCheckVoiceBarLimitDb;
  csLimitVoiceShare = 0.72;
  csLimitBassShareHigh = 0.85;
  csLimitBassShareLow = 0.05;
  csLimitHighsDb = -30.0;
  csLimitHighsBarDb = -24.0;
  csLimitInKey = 0.75;
  csLimitInChord = 0.25;
  csLimitLiftDb = 0.5;
  csLimitLiftBrightDb = 1.5;
  csLimitLiftUnderDb = 1.0;
  csLimitBuildDb = 0.5;
  csLimitBuildBrightDb = 1.0;
  csLiftNames: array[0..5] of string = ('lift', 'drop', 'chorus', 'climax', 'peak', 'high');
  csBuildNames: array[0..5] of string = ('build', 'buildup', 'build_up', 'rise', 'riser', 'climb');
  csTransitionInstruments: array[0..1] of string = ('riser', 'boom');
  csTempoRatios: array[0..6] of Double = (1.0, 2.0, 0.5, 2 / 3, 1.5, 4 / 3, 0.75);
  csTempoRatioNames: array[0..6] of string = ('', 'double time', 'half time', '2/3', '3/2', '4/3', '3/4');
  csChordMinSeconds = 0.5;
  csChordTrackShare = 0.05;
  csMaxCutDb = 20;
  csRiserShare = 0.1;
  // Krumhansl-Kessler key profiles (major, minor), tonic first, and the names of measure.py.
  csMajorProfile: array[0..11] of Double = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88);
  csMinorProfile: array[0..11] of Double = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17);
  csPitchNames: array[0..11] of string = ('C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B');
  csOnsetHop = 480;
  csOnsetFrame = 2048;

// ----- words: numbers as Python writes them --------------------------------------------------------

// f"{Value:+.{Digits}f}".
function Signed(Value: Double; Digits: integer): string;
begin
  Result := SynthFixedText(Value, Digits);
  if (Result <> '') and (Result[1] <> '-') and not IsNan(Value) then Result := '+' + Result;
end;

// f"{Value:+g}".
function ShortSigned(Value: Double): string;
begin
  Result := SynthShortText(Value);
  if (Result[1] <> '-') then Result := '+' + Result;
end;

function PadRight(const Text: string; Width: integer): string;
begin
  Result := Text;
  if Length(Result) < Width then Result := Result + StringOfChar(' ', Width - Length(Result));
end;

function PadLeft(const Text: string; Width: integer): string;
begin
  Result := Text;
  if Length(Result) < Width then Result := StringOfChar(' ', Width - Length(Result)) + Result;
end;

procedure AddText(var Lines: TStringArray; const Text: string);
begin
  SetLength(Lines, Length(Lines) + 1);
  Lines[High(Lines)] := Text;
end;

function Joined(const Items: TStringArray; const Separator: string): string;
var
  ItemPos: integer;
begin
  Result := '';
  for ItemPos := 0 to High(Items) do
  begin
    if ItemPos > 0 then Result := Result + Separator;
    Result := Result + Items[ItemPos];
  end;
end;

function DbOf(Power: Double): Double;
begin
  Result := 10 * Log10(Max(Power, 1e-30));
end;

function IsOneOf(const Name: string; const Names: array of string): boolean;
var
  NamePos: integer;
begin
  for NamePos := 0 to High(Names) do
    if Names[NamePos] = Name then Exit(True);
  Result := False;
end;

// ----- measuring ------------------------------------------------------------------------------------

// The mean of the channels' samples FirstPos .. FirstPos + Count - 1.
function MonoOf(const Channels: TSynthChannels; FirstPos, Count: Int64): TSynthSignal;
var
  SamplePos, ChannelPos: integer;
  Sum: Double;
begin
  Result := nil;
  SetLength(Result, Count);
  for SamplePos := 0 to Count - 1 do
  begin
    Sum := 0;
    for ChannelPos := 0 to High(Channels) do Sum := Sum + Channels[ChannelPos][FirstPos + SamplePos];
    Result[SamplePos] := Sum / Length(Channels);
  end;
end;

// Samples between the frames: 20 per second up to 80 s, fewer for longer pieces (check.py frame_hop).
function FrameHop(Seconds: Double): integer;
begin
  Result := Max(csSynthRate div 20, Ceil(Seconds * csSynthRate / 1600 / 100) * 100);
end;

{ Hann-windowed spectra of 4096 samples every Hop samples, centred on the hop's middle (wrapped round
  for a loop): each band's power, times Response per bin when given; WithImage: the picture's dB. }
function MeasureFrames(var Fft: TSynthFFT; const Mono: TSynthSignal; Loop: boolean; Hop: integer;
  const Response: TSynthSignal; WithImage: boolean = False): TCheckFrames;
var
  Window, Frame, Re, Im, BinDb, RowWeight: TSynthSignal;
  SampleCount, FrameCount, FramePos, SamplePos, SourcePos, BinPos, RowPos: integer;
  Norm, Hz, Power, RowHz: Double;
  Band: TCheckBand;
  Wrapped: boolean;
  RowBin: array of integer;
begin
  Result.Image := nil;
  BinDb := nil;
  RowBin := nil;
  RowWeight := nil;
  if WithImage then
  begin
    // np.geomspace(16000, 30, 200), each row as np.interp between two bins.
    SetLength(RowBin, csSynthSpectrogramRows);
    SetLength(RowWeight, csSynthSpectrogramRows);
    for RowPos := 0 to csSynthSpectrogramRows - 1 do
    begin
      if RowPos = 0 then RowHz := csSynthSpectrogramTopHz
      else if RowPos = csSynthSpectrogramRows - 1 then RowHz := csSynthSpectrogramBottomHz
      else RowHz := Math.Power(10, Log10(csSynthSpectrogramTopHz) + (Log10(csSynthSpectrogramBottomHz) -
        Log10(csSynthSpectrogramTopHz)) * RowPos / (csSynthSpectrogramRows - 1));
      Hz := RowHz / (csSynthRate / csFrameSize);
      RowBin[RowPos] := Min(Trunc(Hz), csFrameSize div 2 - 1);
      RowWeight[RowPos] := Hz - RowBin[RowPos];
    end;
    SetLength(BinDb, csFrameSize div 2 + 1);
  end;
  SampleCount := Length(Mono);
  FrameCount := Max(1, SampleCount div Hop);
  Wrapped := Loop and (SampleCount > csFrameSize);
  Window := SynthHann(csFrameSize);
  Norm := 0;
  for SamplePos := 0 to csFrameSize - 1 do Norm := Norm + Window[SamplePos];
  Norm := Sqr(Norm / 2);
  SetLength(Result.Centres, FrameCount);
  for Band := Low(TCheckBand) to High(TCheckBand) do
  begin
    Result.Bands[Band] := nil;
    SetLength(Result.Bands[Band], FrameCount);
  end;
  SetLength(Frame, csFrameSize);
  if WithImage then SetLength(Result.Image, csSynthSpectrogramRows * FrameCount);
  for FramePos := 0 to FrameCount - 1 do
  begin
    Result.Centres[FramePos] := Int64(FramePos) * Hop + Hop div 2;
    for SamplePos := 0 to csFrameSize - 1 do
    begin
      SourcePos := Result.Centres[FramePos] - csFrameSize div 2 + SamplePos;
      if Wrapped then
        Frame[SamplePos] := Mono[SynthFloorMod(SourcePos, SampleCount)] * Window[SamplePos]
      else if (SourcePos >= 0) and (SourcePos < SampleCount) then
        Frame[SamplePos] := Mono[SourcePos] * Window[SamplePos]
      else
        Frame[SamplePos] := 0;
    end;
    SynthRealFFT(Fft, Frame, Re, Im);
    for BinPos := 0 to csFrameSize div 2 do
    begin
      Hz := BinPos * (csSynthRate / csFrameSize);
      Power := (Sqr(Re[BinPos]) + Sqr(Im[BinPos])) / Norm;
      if Response <> nil then Power := Power * Response[BinPos];
      for Band := Low(TCheckBand) to High(TCheckBand) do
        if (Hz >= csBandLow[Band]) and (Hz < csBandHigh[Band]) then
          Result.Bands[Band][FramePos] := Result.Bands[Band][FramePos] + Power;
      if WithImage then BinDb[BinPos] := 10 * Log10(Max(Power, 1e-14));
    end;
    if WithImage then
      for RowPos := 0 to csSynthSpectrogramRows - 1 do
        Result.Image[RowPos * FrameCount + FramePos] := BinDb[RowBin[RowPos]] * (1 - RowWeight[RowPos]) +
          BinDb[RowBin[RowPos] + 1] * RowWeight[RowPos];
  end;
end;

// The power response of the master filter on the frames' bins (check.py master_response).
function MasterResponse(Lowpass, Highpass: Double): TSynthSignal;
var
  BinPos: integer;
  Hz: Double;
begin
  SetLength(Result, csFrameSize div 2 + 1);
  for BinPos := 0 to High(Result) do
  begin
    Hz := BinPos * (csSynthRate / csFrameSize);
    Result[BinPos] := Sqr(SynthHighpassGain(Hz, Highpass, 2) * SynthLowpassGain(Hz, Lowpass, 2));
  end;
end;

{ The power in each pitch class (C first) between 60 Hz and 2.5 kHz, from one spectrum of the whole
  of Mono (measure.chroma_power; not normalised). }
function ChromaPower(var Fft: TSynthFFT; const Mono: TSynthSignal): TChroma;
var
  Re, Im: TSynthSignal;
  BinPos, PitchClass: integer;
  BinHz, Hz: Double;
begin
  for PitchClass := 0 to 11 do Result[PitchClass] := 0;
  if Length(Mono) = 0 then Exit;
  SynthRealFFT(Fft, Mono, Re, Im);
  BinHz := 1.0 / (Length(Mono) * (1.0 / csSynthRate));
  for BinPos := 0 to High(Re) do
  begin
    Hz := BinPos * BinHz;
    if (Hz < 60.0) or (Hz > 2500.0) then Continue;
    PitchClass := SynthFloorMod(Round(12 * Log2(Hz / 440.0) + 69), 12);
    Result[PitchClass] := Result[PitchClass] + Sqr(Re[BinPos]) + Sqr(Im[BinPos]);
  end;
end;

// The share of the power in each pitch class (measure.chroma; sums to 1).
function Chroma(var Fft: TSynthFFT; const Mono: TSynthSignal): TChroma;
var
  PitchClass: integer;
  Total: Double;
begin
  Result := ChromaPower(Fft, Mono);
  Total := 0;
  for PitchClass := 0 to 11 do Total := Total + Result[PitchClass];
  Total := Max(Total, 1e-30);
  for PitchClass := 0 to 11 do Result[PitchClass] := Result[PitchClass] / Total;
end;

function ChromaSum(const Power: TChroma): Double;
var
  PitchClass: integer;
begin
  Result := 0;
  for PitchClass := 0 to 11 do Result := Result + Power[PitchClass];
end;

// The correlation of Profile with each of the 24 keys' profiles, C major first, then the minors.
procedure KeyFits(const Profile: TChroma; out Fits: TSynthSignal; out Names: TStringArray);
var
  Mode, Tonic, PitchClass, FitPos: integer;
  Shape: array[0..11] of Double;
  MeanX, MeanY, Cov, VarX, VarY: Double;
begin
  SetLength(Fits, 24);
  SetLength(Names, 24);
  for Mode := 0 to 1 do
    for Tonic := 0 to 11 do
    begin
      for PitchClass := 0 to 11 do
        if Mode = 0 then Shape[PitchClass] := csMajorProfile[SynthFloorMod(PitchClass - Tonic, 12)]
        else Shape[PitchClass] := csMinorProfile[SynthFloorMod(PitchClass - Tonic, 12)];
      MeanX := 0;
      MeanY := 0;
      for PitchClass := 0 to 11 do
      begin
        MeanX := MeanX + Profile[PitchClass];
        MeanY := MeanY + Shape[PitchClass];
      end;
      MeanX := MeanX / 12;
      MeanY := MeanY / 12;
      Cov := 0;
      VarX := 0;
      VarY := 0;
      for PitchClass := 0 to 11 do
      begin
        Cov := Cov + (Profile[PitchClass] - MeanX) * (Shape[PitchClass] - MeanY);
        VarX := VarX + Sqr(Profile[PitchClass] - MeanX);
        VarY := VarY + Sqr(Shape[PitchClass] - MeanY);
      end;
      FitPos := Mode * 12 + Tonic;
      Fits[FitPos] := Cov / Sqrt(VarX * VarY);
      if Mode = 0 then Names[FitPos] := csPitchNames[Tonic] + ' major' else Names[FitPos] := csPitchNames[Tonic] + ' minor';
    end;
end;

{ The rise of the sound every 10 ms: the positive change of the log spectrum (2048-sample Hann frames)
  summed over 30 Hz - 8 kHz, minus its local mean (measure.onset_strength). }
function OnsetStrength(var Fft: TSynthFFT; const Mono: TSynthSignal): TSynthSignal;
var
  Window, Frame, Re, Im, Previous, Current, Flux: TSynthSignal;
  FrameCount, FramePos, SamplePos, BinPos, FirstBin, LastBin, FluxCount, SumPos: integer;
  Hz, Rise, Mean: Double;
begin
  Result := nil;
  if Length(Mono) < csOnsetFrame then Exit;
  FrameCount := Max(1, (Length(Mono) - csOnsetFrame) div csOnsetHop + 1);
  Window := SynthHann(csOnsetFrame);
  FirstBin := -1;
  LastBin := -1;
  for BinPos := 0 to csOnsetFrame div 2 do
  begin
    Hz := BinPos * (csSynthRate / csOnsetFrame);
    if (Hz >= 30) and (Hz <= 8000) then
    begin
      if FirstBin < 0 then FirstBin := BinPos;
      LastBin := BinPos;
    end;
  end;
  SetLength(Frame, csOnsetFrame);
  SetLength(Current, LastBin - FirstBin + 1);
  FluxCount := FrameCount - 1;
  SetLength(Flux, Max(FluxCount, 0));
  for FramePos := 0 to FrameCount - 1 do
  begin
    for SamplePos := 0 to csOnsetFrame - 1 do
      Frame[SamplePos] := Mono[FramePos * csOnsetHop + SamplePos] * Window[SamplePos];
    SynthRealFFT(Fft, Frame, Re, Im);
    for BinPos := FirstBin to LastBin do
      Current[BinPos - FirstBin] := LnXP1(1000 * Sqrt(Sqr(Re[BinPos]) + Sqr(Im[BinPos])));
    if FramePos > 0 then
    begin
      Rise := 0;
      for BinPos := 0 to High(Current) do Rise := Rise + Max(Current[BinPos] - Previous[BinPos], 0.0);
      Flux[FramePos - 1] := Rise;
    end;
    Previous := Copy(Current);
  end;
  // numpy.convolve(flux, ones(50) / 50, 'same'): the mean of flux[i - 25 .. i + 24].
  if FluxCount < 50 then Exit(nil);
  SetLength(Result, FluxCount);
  for FramePos := 0 to FluxCount - 1 do
  begin
    Mean := 0;
    for SumPos := Max(0, FramePos - 25) to Min(FluxCount - 1, FramePos + 24) do Mean := Mean + Flux[SumPos] / 50;
    Result[FramePos] := Max(Flux[FramePos] - Mean, 0.0);
  end;
end;

{ The tempo (quarter notes per minute) the onsets repeat at, 70 to 180 BPM; False when there is no
  clear beat (the autocorrelation's best peak under 0.2) (measure.tempo). }
function MeasureTempo(var Fft: TSynthFFT; const Mono: TSynthSignal; out Bpm: Double): boolean;
const
  csLowBpm = 70.0;
  csHighBpm = 180.0;
var
  Onsets: TSynthSignal;
  Count, OnsetPos, Lag, FirstLag, LastLag, Best: integer;
  Mean, Energy, Rate, A, B, C, Shift: Double;
  Correlation: array of Double;

  function Correlated(LagSteps: integer): Double;
  var
    Pos: integer;
  begin
    Result := 0;
    for Pos := 0 to Count - 1 - LagSteps do Result := Result + Onsets[Pos] * Onsets[Pos + LagSteps];
    Result := Result / Energy;
  end;

begin
  Bpm := 0;
  Onsets := OnsetStrength(Fft, Mono);
  Count := Length(Onsets);
  if Count = 0 then Exit(False);
  Mean := 0;
  for OnsetPos := 0 to Count - 1 do Mean := Mean + Onsets[OnsetPos];
  Mean := Mean / Count;
  Energy := 0;
  for OnsetPos := 0 to Count - 1 do
  begin
    Onsets[OnsetPos] := Onsets[OnsetPos] - Mean;
    Energy := Energy + Sqr(Onsets[OnsetPos]);
  end;
  if Energy <= 0 then Exit(False);
  Rate := csSynthRate / csOnsetHop;
  FirstLag := Trunc(Rate * 60 / csHighBpm);
  LastLag := Trunc(Rate * 60 / csLowBpm) + 1;
  SetLength(Correlation, LastLag + 2);
  for Lag := Max(0, FirstLag - 1) to LastLag + 1 do
    if Lag < Count then Correlation[Lag] := Correlated(Lag) else Correlation[Lag] := 0;
  Best := FirstLag;
  for Lag := FirstLag to LastLag do
    if Correlation[Lag] > Correlation[Best] then Best := Lag;
  if Correlation[Best] < 0.2 then Exit(False);
  A := Correlation[Best - 1];
  B := Correlation[Best];
  C := Correlation[Best + 1];
  if A - 2 * B + C <> 0 then Shift := 0.5 * (A - C) / (A - 2 * B + C) else Shift := 0;
  Bpm := 60 * Rate / (Best + Shift);
  Result := True;
end;

// The integrated loudness of Power[FirstPos .. EndPos) (check.py _gated).
function Gated(const Power: TSynthSignal; FirstPos, EndPos: Int64): Double;
begin
  Result := SynthGatedLoudness(Power, Max(0, FirstPos), Min(Length(Power), EndPos));
end;

// Loudness (LUFS, ungated) of 3 s windows every 0.5 s, wrapped round for a loop (check.py _short_term).
function ShortTerm(const Power: TSynthSignal; Loop: boolean): TSynthSignal;
const
  csStep = csSynthRate div 2;
  csWidth = 6;
var
  Steps, Extended: TSynthSignal;
  StepCount, StepPos, SamplePos, WindowPos: integer;
  Sum, Mean: Double;
begin
  StepCount := Length(Power) div csStep;
  SetLength(Steps, StepCount);
  for StepPos := 0 to StepCount - 1 do
  begin
    Sum := 0;
    for SamplePos := StepPos * csStep to (StepPos + 1) * csStep - 1 do Sum := Sum + Power[SamplePos];
    Steps[StepPos] := Sum;
  end;
  if StepCount < csWidth then
  begin
    Mean := 0;
    for SamplePos := 0 to High(Power) do Mean := Mean + Power[SamplePos];
    if Length(Power) > 0 then Mean := Mean / Length(Power);
    SetLength(Result, 1);
    Result[0] := -0.691 + DbOf(Mean);
    Exit;
  end;
  Extended := Copy(Steps);
  if Loop then
  begin
    SetLength(Extended, StepCount + csWidth - 1);
    for StepPos := 0 to csWidth - 2 do Extended[StepCount + StepPos] := Steps[StepPos];
  end;
  SetLength(Result, Length(Extended) - csWidth + 1);
  for WindowPos := 0 to High(Result) do
  begin
    Sum := 0;
    for StepPos := WindowPos to WindowPos + csWidth - 1 do Sum := Sum + Extended[StepPos];
    Result[WindowPos] := -0.691 + 10 * Log10(Max(Sum / (csWidth * csStep), 1e-30));
  end;
end;

function SynthSeamRatio(const Channels: TSynthChannels): Double;
var
  Steps: TSynthSignal;
  SamplePos, SampleCount: integer;
  Jump: Double;
begin
  SampleCount := Length(Channels[0]);
  // Under 2 samples there is no step to measure: no click.
  if SampleCount < 2 then Exit(0);
  SetLength(Steps, SampleCount - 1);
  for SamplePos := 0 to SampleCount - 2 do
    Steps[SamplePos] := Max(Abs(Channels[0][SamplePos + 1] - Channels[0][SamplePos]),
      Abs(Channels[1][SamplePos + 1] - Channels[1][SamplePos]));
  Jump := Max(Abs(Channels[0][0] - Channels[0][SampleCount - 1]), Abs(Channels[1][0] - Channels[1][SampleCount - 1]));
  Result := Jump / Max(SynthQuantile(Steps, 0.999), 1e-12);
end;

// The mean band power of the frames centred in [FirstPos, EndPos), in dB; -300 when none (check.py _band_level).
function BandLevel(const Frames: TCheckFrames; Band: TCheckBand; FirstPos, EndPos: Int64): Double;
var
  FramePos, Count: integer;
  Sum: Double;
begin
  Sum := 0;
  Count := 0;
  for FramePos := 0 to High(Frames.Centres) do
    if (Frames.Centres[FramePos] >= FirstPos) and (Frames.Centres[FramePos] < EndPos) then
    begin
      Sum := Sum + Frames.Bands[Band][FramePos];
      Inc(Count);
    end;
  if Count = 0 then Result := -300.0 else Result := DbOf(Sum / Count);
end;

function BandSum(const Frames: TCheckFrames; Band: TCheckBand): Double;
var
  FramePos: integer;
begin
  Result := 0;
  for FramePos := 0 to High(Frames.Bands[Band]) do Result := Result + Frames.Bands[Band][FramePos];
end;

// ----- the stems ------------------------------------------------------------------------------------

procedure TCheckStems.MeasureTrack(TrackPos: integer; const Channels: TSynthChannels; FirstPos, SampleCount: Int64);
var
  Mono, Piece: TSynthSignal;
  ChannelPos, SamplePos, SlotPos: integer;
  Peak, Seam: Double;
  Fft: TSynthFFT;
begin
  Fft := Default(TSynthFFT);
  try
    Mono := MonoOf(Channels, FirstPos, SampleCount);
    Frames[TrackPos] := MeasureFrames(Fft, Mono, Score.Loop, Hop, Response);
    Peak := 0;
    Seam := 0;
    for ChannelPos := 0 to High(Channels) do
    begin
      for SamplePos := FirstPos to FirstPos + SampleCount - 1 do Peak := Max(Peak, Abs(Channels[ChannelPos][SamplePos]));
      Seam := Max(Seam, Abs(Channels[ChannelPos][FirstPos] - Channels[ChannelPos][FirstPos + SampleCount - 1]));
    end;
    Peaks[TrackPos] := Peak;
    Seams[TrackPos] := Seam;
    if not IsPitched[TrackPos] then Exit;
    SetLength(ChordPower[TrackPos], Length(Slots));
    for SlotPos := 0 to High(Slots) do
    begin
      Piece := Copy(Mono, Slots[SlotPos].Start, Slots[SlotPos].Stop - Slots[SlotPos].Start);
      ChordPower[TrackPos][SlotPos] := ChromaPower(Fft, Piece);
    end;
  finally
    SynthFFTRelease(Fft);
  end;
end;

procedure TCheckStems.SumPitched(TrackPos: integer; const Channels: TSynthChannels; FirstPos, SampleCount: Int64);
var
  ChannelPos, SamplePos: integer;
begin
  if not IsPitched[TrackPos] then Exit;
  if Pitched = nil then
  begin
    SetLength(Pitched, Length(Channels));
    for ChannelPos := 0 to High(Channels) do Pitched[ChannelPos] := Copy(Channels[ChannelPos], FirstPos, SampleCount);
  end
  else
    for ChannelPos := 0 to High(Channels) do
      for SamplePos := 0 to SampleCount - 1 do
        Pitched[ChannelPos][SamplePos] := Pitched[ChannelPos][SamplePos] + Channels[ChannelPos][FirstPos + SamplePos];
end;

// ----- the analysis of the whole piece ---------------------------------------------------------------

function TCheckAnalysis.TaskCount: integer;
begin
  // The chroma of the pitched sound, each section's, K-weighting and true peak per channel, tempo, frames.
  Result := 1 + Length(SectionFirsts) + 2 * Length(X) + 2;
end;

procedure TCheckAnalysis.RunTask(TaskPos: integer);
var
  Fft: TSynthFFT;
  SectionPos, ChannelPos: integer;
  One: TSynthChannels;
begin
  Fft := Default(TSynthFFT);
  try
    if TaskPos = 0 then
      Profile := Chroma(Fft, MonoOf(ChromaSource, 0, Length(Mono)))
    else if TaskPos <= Length(SectionFirsts) then
    begin
      SectionPos := TaskPos - 1;
      HasSectionChroma[SectionPos] := SectionEnds[SectionPos] - SectionFirsts[SectionPos] > csFrameSize;
      if HasSectionChroma[SectionPos] then
        SectionChroma[SectionPos] := Chroma(Fft, MonoOf(ChromaSource, SectionFirsts[SectionPos],
          SectionEnds[SectionPos] - SectionFirsts[SectionPos]));
    end
    else if TaskPos <= Length(SectionFirsts) + 2 * Length(X) then
    begin
      ChannelPos := TaskPos - 1 - Length(SectionFirsts);
      SetLength(One, 1);
      One[0] := X[ChannelPos mod Length(X)];
      if ChannelPos < Length(X) then ChannelPower[ChannelPos] := SynthKWeightedPower(Fft, One)
      else ChannelPeaks[ChannelPos - Length(X)] := SynthTruePeak(One);
    end
    else if TaskPos = TaskCount - 2 then
      HasTempo := MeasureTempo(Fft, Mono, Tempo)
    else
      Frames := MeasureFrames(Fft, Mono, Loop, Hop, nil, True);
  finally
    SynthFFTRelease(Fft);
  end;
end;

procedure TCheckAnalysis.RunTasks(Index, ThreadCount: integer);
var
  TaskPos: integer;
  SavedMask: TFPUExceptionMask;
begin
  // The FPU mask is per thread: numpy's float rules here too.
  SavedMask := SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  try
    repeat
      if NeuralAtomicRead(Cancelled) <> 0 then Break;
      TaskPos := NeuralAtomicIncrement(NextTask) - 1;
      if TaskPos >= TaskCount then Break;
      try
        RunTask(TaskPos);
      finally
        NeuralAtomicIncrement(DoneCount);
      end;
    until False;
  finally
    SetExceptionMask(SavedMask);
  end;
end;

// ----- the score ------------------------------------------------------------------------------------

function SynthExcerptScore(const Score: TSynthScore; const Bars: TSynthBarRange): TSynthScore;
var
  SectionPos, NewPos, ChordPos, TrackPos, PartPos, FirstBar, EndBar: integer;
  Shift, LowSample, HighSample, ChordStart, ChordStop: Int64;
  NewIndex: array of integer;
  Section: TSynthSection;
  Title: string;
begin
  Result := Score;
  Result.Sections := nil;
  SetLength(NewIndex, Length(Score.Sections));
  Shift := Int64(Bars.FirstBar) * Score.Bar;
  for SectionPos := 0 to High(Score.Sections) do
  begin
    NewIndex[SectionPos] := -1;
    FirstBar := Max(Score.Sections[SectionPos].FirstBar, Bars.FirstBar);
    EndBar := Min(Score.Sections[SectionPos].FirstBar + Score.Sections[SectionPos].Bars, Bars.EndBar);
    if FirstBar >= EndBar then Continue;
    LowSample := Int64(FirstBar) * Score.Bar;
    HighSample := Int64(EndBar) * Score.Bar;
    Section := Score.Sections[SectionPos];
    Section.FirstBar := FirstBar - Bars.FirstBar;
    Section.Bars := EndBar - FirstBar;
    Section.Chords := nil;
    for ChordPos := 0 to High(Score.Sections[SectionPos].Chords) do
    begin
      ChordStart := Score.Sections[SectionPos].Chords[ChordPos].Start;
      ChordStop := ChordStart + Score.Sections[SectionPos].Chords[ChordPos].Length;
      if (ChordStart >= HighSample) or (ChordStop <= LowSample) then Continue;
      SetLength(Section.Chords, Length(Section.Chords) + 1);
      Section.Chords[High(Section.Chords)] := Score.Sections[SectionPos].Chords[ChordPos];
      Section.Chords[High(Section.Chords)].Start := Max(ChordStart, LowSample) - Shift;
      Section.Chords[High(Section.Chords)].Length := Min(ChordStop, HighSample) - Max(ChordStart, LowSample);
    end;
    NewPos := Length(Result.Sections);
    SetLength(Result.Sections, NewPos + 1);
    Result.Sections[NewPos] := Section;
    NewIndex[SectionPos] := NewPos;
  end;
  Result.Tracks := nil;
  SetLength(Result.Tracks, Length(Score.Tracks));
  for TrackPos := 0 to High(Score.Tracks) do
  begin
    Result.Tracks[TrackPos] := Score.Tracks[TrackPos];
    Result.Tracks[TrackPos].Parts := nil;
    for PartPos := 0 to High(Score.Tracks[TrackPos].Parts) do
      if NewIndex[Score.Tracks[TrackPos].Parts[PartPos].SectionIndex] >= 0 then
      begin
        SetLength(Result.Tracks[TrackPos].Parts, Length(Result.Tracks[TrackPos].Parts) + 1);
        Result.Tracks[TrackPos].Parts[High(Result.Tracks[TrackPos].Parts)] := Score.Tracks[TrackPos].Parts[PartPos];
        Result.Tracks[TrackPos].Parts[High(Result.Tracks[TrackPos].Parts)].SectionIndex :=
          NewIndex[Score.Tracks[TrackPos].Parts[PartPos].SectionIndex];
      end;
  end;
  Title := Score.Title;
  if Title = '' then Title := ChangeFileExt(ExtractFileName(Score.Origin), '');
  if Bars.EndBar - Bars.FirstBar > 1 then
    Result.Title := Format('%s, bars %d-%d', [Title, Bars.FirstBar + 1, Bars.EndBar])
  else
    Result.Title := Format('%s, bars %d', [Title, Bars.EndBar]);
  Result.Loop := False;
end;

// The position of section Name's part in Track, -1 when the track rests there.
function PartIn(const Score: TSynthScore; const Track: TSynthTrack; const SectionName: string): integer;
var
  PartPos: integer;
begin
  for PartPos := 0 to High(Track.Parts) do
    if Score.Sections[Track.Parts[PartPos].SectionIndex].Name = SectionName then Exit(PartPos);
  Result := -1;
end;

function Plays(const Score: TSynthScore; const Track: TSynthTrack; const SectionName: string): boolean;
begin
  Result := PartIn(Score, Track, SectionName) >= 0;
end;

// A track's constant volume (dB) in a section; False with a volume curve there (check.py _part_volume).
function PartVolume(const Score: TSynthScore; const Track: TSynthTrack; const SectionName: string;
  out VolumeDb: Double): boolean;
var
  PartPos: integer;
begin
  PartPos := PartIn(Score, Track, SectionName);
  VolumeDb := 0;
  Result := (PartPos >= 0) and (Length(Track.Parts[PartPos].VolumeCurve.Points) = 0);
  if Result then VolumeDb := Track.Parts[PartPos].VolumeDb;
end;

function PartSectionNames(const Score: TSynthScore; const Track: TSynthTrack): TStringArray;
var
  PartPos: integer;
begin
  Result := nil;
  for PartPos := 0 to High(Track.Parts) do AddText(Result, Score.Sections[Track.Parts[PartPos].SectionIndex].Name);
end;

// ----- advice ---------------------------------------------------------------------------------------

function RoundDb(Value: Double): integer;
begin
  Result := Round(Min(csMaxCutDb, Max(2.0, Ceil(Value))));
end;

{ Playing: the sections of Sections that Track plays; True when they are every section it plays,
  all at one constant volume, OneLevel (the first case of check.py _volume_text and _volume_ops). }
function IsOneVolume(const Score: TSynthScore; const Track: TSynthTrack; const Sections: TStringArray;
  out Playing: TStringArray; out OneLevel: Double): boolean;
var
  Owned: TStringArray;
  SectionPos, CoveredCount: integer;
  Level: Double;
  IsSame, AllConstant: boolean;
begin
  Playing := nil;
  for SectionPos := 0 to High(Sections) do
    if Plays(Score, Track, Sections[SectionPos]) then AddText(Playing, Sections[SectionPos]);
  Owned := PartSectionNames(Score, Track);
  // set(playing) == set(track.parts): every part's section is in Playing.
  CoveredCount := 0;
  for SectionPos := 0 to High(Owned) do
    if IsOneOf(Owned[SectionPos], Playing) then Inc(CoveredCount);
  IsSame := True;
  AllConstant := True;
  OneLevel := 0;
  for SectionPos := 0 to High(Owned) do
  begin
    if not PartVolume(Score, Track, Owned[SectionPos], Level) then AllConstant := False
    else if SectionPos = 0 then OneLevel := Level
    else if Level <> OneLevel then IsSame := False;
  end;
  Result := (CoveredCount = Length(Owned)) and AllConstant and IsSame and (Length(Owned) > 0);
end;

{ The score change that moves Track's volume by Change dB in Sections: its "volume" when it covers
  every section the track plays at one level, else its "sections" (check.py _volume_text, as JSON). }
function VolumeText(const Score: TSynthScore; const Track: TSynthTrack; const Sections: TStringArray;
  Change: Double): string;
var
  Playing: TStringArray;
  SectionPos: integer;
  Level, FirstLevel: Double;
  Items: string;
begin
  if IsOneVolume(Score, Track, Sections, Playing, FirstLevel) then
    Exit(Format('`"%s": {"volume": %s}` (now %s)', [Track.Name, SynthShortText(FirstLevel + Change), SynthShortText(FirstLevel)]));
  Items := '';
  for SectionPos := 0 to High(Playing) do
  begin
    if SectionPos > 0 then Items := Items + ', ';
    if PartVolume(Score, Track, Playing[SectionPos], Level) then
      Items := Items + Format('"%s": {"volume": %s}', [Playing[SectionPos], SynthShortText(Level + Change)])
    else
      Items := Items + Format('"%s": {"volume": ...}', [Playing[SectionPos]]);
  end;
  Result := Format('`"%s": {"sections": {%s}}` (%s dB)', [Track.Name, Items, ShortSigned(Change)]);
end;

// No edit (check.py's None in a Fix's edits).
function NoEdit: TSynthCheckEdit;
begin
  Result := Default(TSynthCheckEdit);
  Result.FixIndex := -1;
end;

// The edit EditLabel doing Ops (freed here); none when Ops is empty.
function EditOf(const EditLabel: string; Ops: TJSONArray): TSynthCheckEdit;
begin
  Result := NoEdit;
  try
    if Ops.Count = 0 then Exit;
    Result.EditLabel := EditLabel;
    Result.Ops := SynthCompactJSONText(Ops);
  finally
    Ops.Free;
  end;
end;

{ Adds to Ops the edits VolumeText names (check.py _volume_ops): False, adding nothing, when a
  volume curve is in the way or Track plays in none of Sections. }
function VolumeOps(const Score: TSynthScore; const Track: TSynthTrack; const Sections: TStringArray;
  Change: Double; Ops: TJSONArray): boolean;
var
  Playing: TStringArray;
  SectionPos: integer;
  Level: Double;
begin
  if IsOneVolume(Score, Track, Sections, Playing, Level) then
  begin
    Ops.Add(SynthSetOp('tracks.' + Track.Name + '.volume', SynthRoundedJSON(Level + Change, 2)));
    Exit(True);
  end;
  Result := False;
  if Playing = nil then Exit;
  for SectionPos := 0 to High(Playing) do
    if not PartVolume(Score, Track, Playing[SectionPos], Level) then Exit;
  for SectionPos := 0 to High(Playing) do
  begin
    PartVolume(Score, Track, Playing[SectionPos], Level);
    Ops.Add(SynthSetOp('tracks.' + Track.Name + '.sections.' + Playing[SectionPos] + '.volume', SynthRoundedJSON(Level + Change, 2)));
  end;
  Result := True;
end;

{ The edit moving each of the tracks at TrackPositions by Change dB in Sections, as VolumeText says
  (check.py _volume_edit); none when one of them has a volume curve there. }
function VolumeEdit(const Score: TSynthScore; const TrackPositions: array of integer; const Sections: TStringArray;
  Change: Double): TSynthCheckEdit;
var
  Ops: TJSONArray;
  Names, Where: TStringArray;
  TrackPos, SectionPos, OpPos: integer;
  EditLabel: string;
begin
  Ops := TJSONArray.Create;
  Names := nil;
  for TrackPos := 0 to High(TrackPositions) do
  begin
    AddText(Names, Score.Tracks[TrackPositions[TrackPos]].Name);
    if not VolumeOps(Score, Score.Tracks[TrackPositions[TrackPos]], Sections, Change, Ops) then
    begin
      Ops.Free;
      Exit(NoEdit);
    end;
  end;
  Where := nil;
  for SectionPos := 0 to High(Sections) do
    for OpPos := 0 to Ops.Count - 1 do
      if Pos('.sections.' + Sections[SectionPos] + '.', TJSONObject(Ops[OpPos]).Get('path', '')) > 0 then
      begin
        AddText(Where, Sections[SectionPos]);
        Break;
      end;
  if Change > 0 then EditLabel := 'raise ' else EditLabel := 'lower ';
  EditLabel := EditLabel + Joined(Names, ' and ') + ' by ' + SynthShortText(Abs(Change)) + ' dB';
  if Where <> nil then EditLabel := EditLabel + ' in the ' + Joined(Where, ' and ');
  Result := EditOf(EditLabel, Ops);
end;

// "lowpass" or "highpass" Key at Hz on Track, when no part of it has one (check.py _filter_edit).
function FilterEdit(const Track: TSynthTrack; const Key: string; Hz: integer; const EditLabel: string): TSynthCheckEdit;
var
  PartPos: integer;
begin
  for PartPos := 0 to High(Track.Parts) do
    if ((Key = 'lowpass') and (Length(Track.Parts[PartPos].Lowpass.Points) > 0)) or
      ((Key = 'highpass') and (Length(Track.Parts[PartPos].Highpass.Points) > 0)) then Exit(NoEdit);
  Result := EditOf(EditLabel, TJSONArray.Create([SynthSetOp('tracks.' + Track.Name + '.' + Key, TJSONIntegerNumber.Create(Hz))]));
end;

// The edit of the advice that takes Track out of Band otherwise than by its volume (check.py _alternative_edit).
function AlternativeEdit(const Track: TSynthTrack; Band: TCheckBand): TSynthCheckEdit;
var
  PartPos, Octave: integer;
begin
  case Band of
    cbVoice:
      if (Track.Instrument.Kind = sikNote) and (Track.Instrument.Octave <> csSynthNoOctave) then
      begin
        // The one octave every part plays at, below the top one.
        if Track.Parts = nil then Exit(NoEdit);
        Octave := Track.Parts[0].Octave;
        for PartPos := 1 to High(Track.Parts) do
          if Track.Parts[PartPos].Octave <> Octave then Exit(NoEdit);
        if (Octave = csSynthNoOctave) or (Octave >= 8) then Exit(NoEdit);
        Result := EditOf(Format('move %s an octave up (octave %d)', [Track.Name, Octave + 1]),
          TJSONArray.Create([SynthSetOp('tracks.' + Track.Name + '.octave', TJSONIntegerNumber.Create(Octave + 1))]));
      end
      else if Track.Instrument.Kind = sikPad then
        Result := FilterEdit(Track, 'lowpass', 1500, Format('darken %s (lowpass 1500 Hz)', [Track.Name]))
      else
        Result := FilterEdit(Track, 'lowpass', 2000, Format('lowpass 2000 Hz on %s', [Track.Name]));
    cbBass:
      if Track.Instrument.SettingIndex('decay') >= 0 then Result := NoEdit
      else Result := FilterEdit(Track, 'highpass', 60, Format('highpass 60 Hz on %s', [Track.Name]));
  else
    Result := FilterEdit(Track, 'lowpass', 5000, Format('lowpass 5000 Hz on %s', [Track.Name]));
  end;
end;

{ Adds the line Text to Advice with the Edits that do it (check.py Fix; an edit without ops is
  left out). }
procedure AddFix(var Advice: TCheckAdvice; const Text: string; const Edits: array of TSynthCheckEdit);
var
  EditPos: integer;
begin
  for EditPos := 0 to High(Edits) do
    if Edits[EditPos].Ops <> '' then
    begin
      SetLength(Advice.Edits, Length(Advice.Edits) + 1);
      Advice.Edits[High(Advice.Edits)] := Edits[EditPos];
      Advice.Edits[High(Advice.Edits)].FixIndex := Length(Advice.Fixes);
    end;
  AddText(Advice.Fixes, Text);
end;

// Tracks by their share of Band's power in frames centred in [FirstPos, EndPos), largest first (check.py _top).
function TopTracks(Stems: TCheckStems; Band: TCheckBand; FirstPos, EndPos: Int64): TTrackShares;
var
  TrackPos, FramePos, SortPos, InsertPos: integer;
  Whole: Double;
  Item: TTrackShare;
begin
  SetLength(Result, Length(Stems.Frames));
  Whole := 0;
  for TrackPos := 0 to High(Stems.Frames) do
  begin
    Result[TrackPos].TrackPos := TrackPos;
    Result[TrackPos].Share := 0;
    for FramePos := 0 to High(Stems.Frames[TrackPos].Centres) do
      if (Stems.Frames[TrackPos].Centres[FramePos] >= FirstPos) and (Stems.Frames[TrackPos].Centres[FramePos] < EndPos) then
        Result[TrackPos].Share := Result[TrackPos].Share + Stems.Frames[TrackPos].Bands[Band][FramePos];
    Whole := Whole + Result[TrackPos].Share;
  end;
  if Whole = 0 then Whole := 1e-30;
  for TrackPos := 0 to High(Result) do Result[TrackPos].Share := Result[TrackPos].Share / Whole;
  // A stable insertion sort by share, largest first.
  for SortPos := 1 to High(Result) do
  begin
    Item := Result[SortPos];
    InsertPos := SortPos;
    while (InsertPos > 0) and (Result[InsertPos - 1].Share < Item.Share) do
    begin
      Result[InsertPos] := Result[InsertPos - 1];
      Dec(InsertPos);
    end;
    Result[InsertPos] := Item;
  end;
end;

function AllFrames: Int64;
begin
  Result := High(Int64);
end;

// dB to lower tracks holding Share of a band so the band falls ExcessDb; False when they alone cannot.
function CutFor(Share, ExcessDb: Double; out CutDb: Double): boolean;
var
  Keep: Double;
begin
  Keep := Power(10, -ExcessDb / 10) - (1 - Share);
  CutDb := 0;
  Result := (Keep > 0) and (Share > 0);
  if Result then CutDb := -10 * Log10(Keep / Share);
end;

// dB a band must fall for its share of the whole to go from Share down to Limit.
function ExcessForShare(Share, Limit: Double): Double;
begin
  Result := -10 * Log10(Max(Limit * (1 - Share) / Max((1 - Limit) * Share, 1e-12), 1e-12)) + 0.5;
end;

{ One line of advice: which tracks hold Band between FirstPos and EndPos and how far to lower them
  (check.py _lower_tracks), with its edits: lowering them, and the other way for the first. }
function LowerTracks(const Score: TSynthScore; Stems: TCheckStems; Band: TCheckBand; ExcessDb: Double;
  const Sections: TStringArray; const What: string; FirstPos, EndPos: Int64;
  out LowerEdit, OtherEdit: TSynthCheckEdit): string;
var
  Picked: array of integer;
  Top: TTrackShares;
  Found: boolean;
  PickedCount, TopPos: integer;
  Share, CutDb, Change: Double;
  Holders, Lowered: string;
  Track, First: TSynthTrack;
  Octave, PartPos: integer;
  Tone: string;
begin
  LowerEdit := NoEdit;
  OtherEdit := NoEdit;
  Top := TopTracks(Stems, Band, FirstPos, EndPos);
  PickedCount := 0;
  while (PickedCount < Length(Top)) and (Top[PickedCount].Share > 0) do Inc(PickedCount);
  SetLength(Top, PickedCount);
  if Length(Top) = 0 then Exit('lower the busiest parts');
  // The fewest of the top tracks (up to three) that, lowered together, make the band fall enough.
  Found := False;
  Share := 0;
  CutDb := 0;
  PickedCount := 0;
  for TopPos := 0 to Min(2, High(Top)) do
  begin
    Share := Share + Top[TopPos].Share;
    if CutFor(Share, ExcessDb, CutDb) and (CutDb <= csMaxCutDb) then
    begin
      Found := True;
      PickedCount := TopPos + 1;
      Break;
    end;
  end;
  if not Found then PickedCount := Min(2, Length(Top));
  if PickedCount = 1 then
    Holders := Format('`%s` (%s) holds', [Score.Tracks[Top[0].TrackPos].Name,
      Score.Tracks[Top[0].TrackPos].Instrument.Name])
  else
  begin
    Holders := '';
    for TopPos := 0 to PickedCount - 1 do
    begin
      if TopPos > 0 then Holders := Holders + ' and ';
      Track := Score.Tracks[Top[TopPos].TrackPos];
      Holders := Holders + Format('`%s` (%s, %s %%)', [Track.Name, Track.Instrument.Name, SynthFixedText(100 * Top[TopPos].Share, 0)]);
    end;
    Holders := Holders + ' hold';
  end;
  Share := 0;
  for TopPos := 0 to PickedCount - 1 do Share := Share + Top[TopPos].Share;
  if not Found then
    Exit(Format('%s %s %% of %s; lowering them by %d dB is not enough: rest one of them there or swap it for a darker part',
      [Holders, SynthFixedText(100 * Share, 0), What, csMaxCutDb]));
  Change := -RoundDb(CutDb);
  Lowered := '';
  for TopPos := 0 to PickedCount - 1 do
  begin
    if TopPos > 0 then Lowered := Lowered + '; ';
    Lowered := Lowered + VolumeText(Score, Score.Tracks[Top[TopPos].TrackPos], Sections, Change);
  end;
  First := Score.Tracks[Top[0].TrackPos];
  SetLength(Picked, PickedCount);
  for TopPos := 0 to PickedCount - 1 do Picked[TopPos] := Top[TopPos].TrackPos;
  LowerEdit := VolumeEdit(Score, Picked, Sections, Change);
  OtherEdit := AlternativeEdit(First, Band);
  Result := Format('%s %s %% of %s: lower %s; ', [Holders, SynthFixedText(100 * Share, 0), What, Lowered]);
  // Another way than its volume to take the first track out of the band (check.py _alternative).
  case Band of
    cbVoice:
      if First.Instrument.Kind = sikNote then
      begin
        Octave := First.Instrument.Octave;
        for PartPos := 0 to High(First.Parts) do
          if First.Parts[PartPos].Octave <> csSynthNoOctave then
          begin
            Octave := First.Parts[PartPos].Octave;
            Break;
          end;
        Result := Result + Format('or move `%s` an octave up (`"octave": %d`), above the voice''s core, or rest it while ' +
          'the narrator speaks', [First.Name, Octave + 1]);
      end
      else if First.Instrument.Kind = sikPad then
        Result := Result + Format('or darken `%s` (`"settings": {"tone": 1200}` or `"lowpass": 1500`) so it sits under the voice',
          [First.Name])
      else
        Result := Result + Format('or `"lowpass": 2000` on `%s`', [First.Name]);
    cbBass:
      if First.Instrument.SettingIndex('decay') >= 0 then
        Result := Result + Format('or a shorter `%s` (`"settings": {"decay": ...}`)', [First.Name])
      else
        Result := Result + Format('or `"highpass": 60` on `%s` to drop the rumble', [First.Name]);
  else
    begin
      if First.Instrument.SettingIndex('tone') >= 0 then Tone := ' or a darker `"settings": {"tone": ...}`' else Tone := '';
      Result := Result + Format('or `"lowpass": 5000` on `%s`%s', [First.Name, Tone]);
    end;
  end;
end;

// Consecutive runs of the bar numbers (0-based, ascending) as (first, last) pairs.
procedure BarRuns(const Bars: array of integer; out Firsts, Lasts: TSynthIndexArray);
var
  BarPos: integer;
begin
  Firsts := nil;
  Lasts := nil;
  for BarPos := 0 to High(Bars) do
    if (Length(Lasts) > 0) and (Bars[BarPos] = Lasts[High(Lasts)] + 1) then Lasts[High(Lasts)] := Bars[BarPos]
    else
    begin
      SetLength(Firsts, Length(Firsts) + 1);
      SetLength(Lasts, Length(Lasts) + 1);
      Firsts[High(Firsts)] := Bars[BarPos];
      Lasts[High(Lasts)] := Bars[BarPos];
    end;
end;

function SpanWords(First, Last: integer): string;
begin
  if First = Last then Result := Format('bar %d', [First + 1]) else Result := Format('bars %d-%d', [First + 1, Last + 1]);
end;

// The sections that overlap bars First..Last (0-based).
function SectionsOf(const Score: TSynthScore; First, Last: integer): TStringArray;
var
  SectionPos: integer;
begin
  Result := nil;
  for SectionPos := 0 to High(Score.Sections) do
    if (Score.Sections[SectionPos].FirstBar <= Last) and
      (Score.Sections[SectionPos].FirstBar + Score.Sections[SectionPos].Bars - 1 >= First) then
      AddText(Result, Score.Sections[SectionPos].Name);
end;

function AllSectionNames(const Score: TSynthScore): TStringArray;
var
  SectionPos: integer;
begin
  Result := nil;
  for SectionPos := 0 to High(Score.Sections) do AddText(Result, Score.Sections[SectionPos].Name);
end;

function TrackPosOf(const Score: TSynthScore; const Name: string): integer;
begin
  for Result := 0 to High(Score.Tracks) do
    if Score.Tracks[Result].Name = Name then Exit;
  Result := -1;
end;

function IsDrumTrack(const Track: TSynthTrack): boolean;
begin
  Result := Track.Instrument.Kind = sikDrum;
end;

function SteadyFixes(const Score: TSynthScore; const Rows: array of TSynthCheckSection): TCheckAdvice;
var
  Loud, RowPos, TrackPos, NamePos: integer;
  QuietNames, Lower, OnlyLoud: TStringArray;
  Diffs: TSynthSignal;
  QuietMin, Gap, TopDb, Level, Diff: Double;
  Track: TSynthTrack;
  Where, Names: string;
  Change: Double;
begin
  Result := Default(TCheckAdvice);
  if Length(Rows) < 2 then
  begin
    AddFix(Result, 'a gentler arrangement or a compressor; Synth does not level music within a piece', []);
    Exit;
  end;
  Loud := 0;
  for RowPos := 1 to High(Rows) do
    if Rows[RowPos].Lufs > Rows[Loud].Lufs then Loud := RowPos;
  QuietNames := nil;
  QuietMin := Infinity;
  for RowPos := 0 to High(Rows) do
    if Rows[Loud].Lufs - Rows[RowPos].Lufs >= 6 then
    begin
      AddText(QuietNames, Rows[RowPos].Name);
      QuietMin := Min(QuietMin, Rows[RowPos].Lufs);
    end;
  if QuietNames = nil then
  begin
    RowPos := 0;
    for NamePos := 1 to High(Rows) do
      if Rows[NamePos].Lufs < Rows[RowPos].Lufs then RowPos := NamePos;
    AddText(QuietNames, Rows[RowPos].Name);
    QuietMin := Rows[RowPos].Lufs;
  end;
  Gap := Rows[Loud].Lufs - QuietMin;
  for TrackPos := 0 to High(Score.Tracks) do
  begin
    Track := Score.Tracks[TrackPos];
    if not PartVolume(Score, Track, Rows[Loud].Name, TopDb) then Continue;
    Lower := nil;
    Diffs := nil;
    for NamePos := 0 to High(QuietNames) do
      if PartVolume(Score, Track, QuietNames[NamePos], Level) and (TopDb - Level >= 3) then
      begin
        AddText(Lower, QuietNames[NamePos]);
        SetLength(Diffs, Length(Diffs) + 1);
        Diffs[High(Diffs)] := TopDb - Level;
      end;
    if Lower = nil then Continue;
    Diff := MinValue(Diffs);
    Where := '';
    for NamePos := 0 to High(Lower) do
    begin
      if NamePos > 0 then Where := Where + ' and ';
      Where := Where + 'the ' + Lower[NamePos];
    end;
    Change := Round(Min(Diff, Gap) - 3);
    AddFix(Result, Format('`%s` is %s dB quieter in %s than in the %s: %s', [Track.Name, SynthShortText(Diff), Where,
      Rows[Loud].Name, VolumeText(Score, Track, Lower, Change)]), [VolumeEdit(Score, [TrackPos], Lower, Change)]);
  end;
  OnlyLoud := nil;
  for TrackPos := 0 to High(Score.Tracks) do
  begin
    Track := Score.Tracks[TrackPos];
    if not Plays(Score, Track, Rows[Loud].Name) then Continue;
    Names := '';
    for NamePos := 0 to High(QuietNames) do
      if Plays(Score, Track, QuietNames[NamePos]) then Names := 'x';
    if Names = '' then AddText(OnlyLoud, '`' + Track.Name + '`');
  end;
  if OnlyLoud <> nil then
    AddFix(Result, Format('the %s adds %s: let one of them play softly in the %s too, or lower them in the %s',
      [Rows[Loud].Name, Joined(OnlyLoud, ', '), QuietNames[0], Rows[Loud].Name]), []);
  if Length(QuietNames) = 1 then Names := 'is' else Names := 'are';
  AddFix(Result, Format('the %s %s up to %s dB under the %s: keep sections within about 4 dB, and move with ' +
    '`"volume": {"from": -6, "to": 0}` ramps rather than jumps', [Joined(QuietNames, ' and '), Names, SynthFixedText(Gap, 1),
    Rows[Loud].Name]), []);
end;

function PeakFixes(const Score: TSynthScore; Stems: TCheckStems; Plr: Double): TCheckAdvice;
var
  TrackPos, Loudest: integer;
  Change: Double;
  Sections: TStringArray;
begin
  Result := Default(TCheckAdvice);
  if Stems = nil then
  begin
    AddFix(Result, 'a gentle compressor or limiter on the file before using it', []);
    Exit;
  end;
  Loudest := 0;
  for TrackPos := 1 to High(Stems.Peaks) do
    if Stems.Peaks[TrackPos] > Stems.Peaks[Loudest] then Loudest := TrackPos;
  Change := -RoundDb(Plr - csLimitPlrDb + 1);
  Sections := PartSectionNames(Score, Score.Tracks[Loudest]);
  AddFix(Result, Format('`%s` (%s) makes the highest peaks: lower %s, or soften its hits (`o` or `?` steps)',
    [Score.Tracks[Loudest].Name, Score.Tracks[Loudest].Instrument.Name, VolumeText(Score, Score.Tracks[Loudest],
    Sections, Change)]), [VolumeEdit(Score, [Loudest], Sections, Change)]);
end;

function SeamFixes(const Score: TSynthScore; Stems: TCheckStems): TStringArray;
var
  TrackPos, Most: integer;
begin
  Result := nil;
  if Stems = nil then
  begin
    AddText(Result, 'cut the file at a zero crossing on the beat, or cross-fade its end into its start');
    Exit;
  end;
  Most := 0;
  for TrackPos := 1 to High(Stems.Seams) do
    if Stems.Seams[TrackPos] > Stems.Seams[Most] then Most := TrackPos;
  AddText(Result, Format('`%s` jumps most across the seam: let its last note end before the loop''s end',
    [Score.Tracks[Most].Name]));
end;

function VoiceFixes(const Score: TSynthScore; Stems: TCheckStems; const LoudBars: array of integer;
  const BarVoice: TSynthSignal; Bar: Int64): TCheckAdvice;
var
  Firsts, Lasts: TSynthIndexArray;
  RunPos, BarPos: integer;
  Excess: Double;
  Advice: string;
  LowerEdit, OtherEdit: TSynthCheckEdit;
begin
  Result := Default(TCheckAdvice);
  if Stems = nil then
  begin
    AddFix(Result, 'turn the mid-range down (an EQ dip around 1-2 kHz) or pick a darker, sparser piece', []);
    Exit;
  end;
  BarRuns(LoudBars, Firsts, Lasts);
  for RunPos := 0 to Min(2, High(Firsts)) do
  begin
    Excess := -Infinity;
    for BarPos := Firsts[RunPos] to Lasts[RunPos] do Excess := Max(Excess, BarVoice[BarPos]);
    Excess := Excess - csLimitVoiceBarDb + 0.5;
    Advice := LowerTracks(Score, Stems, cbVoice, Excess, SectionsOf(Score, Firsts[RunPos], Lasts[RunPos]),
      'the voice range there', Firsts[RunPos] * Bar, (Lasts[RunPos] + 1) * Bar, LowerEdit, OtherEdit);
    AddFix(Result, SpanWords(Firsts[RunPos], Lasts[RunPos]) + ': ' + Advice, [LowerEdit, OtherEdit]);
  end;
end;

function BandFixes(const Score: TSynthScore; Stems: TCheckStems; Band: TCheckBand; ExcessDb: Double): TCheckAdvice;
var
  What, Advice: string;
  LowerEdit, OtherEdit: TSynthCheckEdit;
begin
  Result := Default(TCheckAdvice);
  if Stems = nil then
  begin
    if Band = cbBass then What := 'cut the lows under 150 Hz' else What := 'cut above 5 kHz';
    AddFix(Result, 'an EQ shelf on the file: ' + What, []);
    Exit;
  end;
  if (Band = cbHighs) and (Score.Lowpass > 8000) then
    AddFix(Result, Format('the score''s `"master": {"lowpass": %s}` lets highs through that the default 4500 Hz would ' +
      'soften: remove it or lower it to 6000', [SynthShortText(Score.Lowpass)]), [EditOf('master lowpass down to 6000 Hz',
      TJSONArray.Create([SynthSetOp('master.lowpass', TJSONIntegerNumber.Create(6000))]))]);
  if Band = cbBass then What := 'the bass' else What := 'the highs';
  Advice := LowerTracks(Score, Stems, Band, ExcessDb, AllSectionNames(Score), What, 0, AllFrames, LowerEdit, OtherEdit);
  AddFix(Result, Advice, [LowerEdit, OtherEdit]);
end;

function LiftFixes(const Score: TSynthScore; Stems: TCheckStems; const Name, Before: string;
  const Spans: array of TSectionSpan; Bar: Int64): TCheckAdvice;
var
  TrackPos, Resting, BestResting, PartPos: integer;
  NowDb, PrevDb, BestPower, TrackPower: Double;
  Top: TTrackShares;
  Track: TSynthTrack;
  Playing: TStringArray;
  FirstPos, EndPos: Int64;
  Main: integer;
  HasBuildFree: boolean;

  procedure SpanOf(const SectionName: string; out A, Z: Int64);
  var
    Pos: integer;
  begin
    A := 0;
    Z := 0;
    for Pos := 0 to High(Spans) do
      if Spans[Pos].Name = SectionName then
      begin
        A := Spans[Pos].FirstBar * Bar;
        Z := (Spans[Pos].FirstBar + Spans[Pos].Bars) * Bar;
      end;
  end;

  // The first track by share there that is not a drum, -1 when none.
  function MainPart(A, Z: Int64): integer;
  var
    Pos: integer;
  begin
    Top := TopTracks(Stems, cbAll, A, Z);
    for Pos := 0 to High(Top) do
      if (Top[Pos].Share > 0) and not IsDrumTrack(Score.Tracks[Top[Pos].TrackPos]) then Exit(Top[Pos].TrackPos);
    Result := -1;
  end;

begin
  Result := Default(TCheckAdvice);
  if Before <> '' then
    for TrackPos := 0 to High(Score.Tracks) do
    begin
      Track := Score.Tracks[TrackPos];
      if Plays(Score, Track, Name) and Plays(Score, Track, Before) and PartVolume(Score, Track, Name, NowDb) and
        PartVolume(Score, Track, Before, PrevDb) and (NowDb < PrevDb) then
        AddFix(Result, Format('`%s` is %s dB quieter in the %s than in the %s: %s', [Track.Name, SynthShortText(PrevDb - NowDb),
          Name, Before, VolumeText(Score, Track, [Name], PrevDb - NowDb + 2)]), [VolumeEdit(Score, [TrackPos], [Name],
          PrevDb - NowDb + 2)]);
    end;
  SpanOf(Name, FirstPos, EndPos);
  Main := MainPart(FirstPos, EndPos);
  if (Main >= 0) and (Result.Fixes = nil) then
    AddFix(Result, 'raise its main part: ' + VolumeText(Score, Score.Tracks[Main], [Name], 3),
      [VolumeEdit(Score, [Main], [Name], 3)]);
  // A part that rests in the lift but plays elsewhere: not a transition sound, not one only in builds.
  BestResting := -1;
  BestPower := 0;
  for Resting := 0 to High(Score.Tracks) do
  begin
    Track := Score.Tracks[Resting];
    if Plays(Score, Track, Name) or IsOneOf(Track.Instrument.Name, csTransitionInstruments) then Continue;
    HasBuildFree := False;
    for PartPos := 0 to High(Track.Parts) do
      if not IsOneOf(Score.Sections[Track.Parts[PartPos].SectionIndex].Name, csBuildNames) then HasBuildFree := True;
    if not HasBuildFree then Continue;
    TrackPower := BandSum(Stems.Frames[Resting], cbAll);
    if (BestResting < 0) or (TrackPower > BestPower) then
    begin
      BestResting := Resting;
      BestPower := TrackPower;
    end;
  end;
  if BestResting >= 0 then
  begin
    Track := Score.Tracks[BestResting];
    Playing := nil;
    for PartPos := 0 to High(Track.Parts) do
      if not IsOneOf(Score.Sections[Track.Parts[PartPos].SectionIndex].Name, csBuildNames) then
        AddText(Playing, Score.Sections[Track.Parts[PartPos].SectionIndex].Name);
    AddFix(Result, Format('bring in a part there: `%s` (%s) plays in the %s but rests in the %s (its `"rest"` / `"only"`)',
      [Track.Name, Track.Instrument.Name, Joined(Playing, ' and '), Name]), []);
  end
  else
    AddFix(Result, Format('add a part that plays only there (`"only": ["%s"]`): a bell or soft lead line, an open hat, a clap',
      [Name]), []);
  if Before <> '' then
  begin
    SpanOf(Before, FirstPos, EndPos);
    Main := MainPart(FirstPos, EndPos);
    if Main >= 0 then
      AddFix(Result, Format('or make the %s smaller: %s', [Before, VolumeText(Score, Score.Tracks[Main], [Before], -3)]),
        [VolumeEdit(Score, [Main], [Before], -3)]);
  end;
end;

function BuildFixes(const Score: TSynthScore; Stems: TCheckStems; const Name: string; FirstPos, EndPos: Int64): TCheckAdvice;
var
  TrackPos, Riser, RaiseDb, NewPos: integer;
  Target, NewName: string;
  IsHere: boolean;
  RampEdit, SweepEdit: TSynthCheckEdit;
  Top: TTrackShares;
  Share, BestShare, Under: Double;
  MidPos: Int64;
  Raised: string;

  function ShareOf(Pos: integer): Double;
  var
    TopPos: integer;
  begin
    Result := 0;
    for TopPos := 0 to High(Top) do
      if Top[TopPos].TrackPos = Pos then Exit(Top[TopPos].Share);
  end;

begin
  Result := Default(TCheckAdvice);
  Target := '';
  for TrackPos := 0 to High(Score.Tracks) do
    if (Target = '') and (Score.Tracks[TrackPos].Instrument.Kind = sikPad) and Plays(Score, Score.Tracks[TrackPos], Name) then
      Target := Score.Tracks[TrackPos].Name;
  for TrackPos := 0 to High(Score.Tracks) do
    if (Target = '') and Plays(Score, Score.Tracks[TrackPos], Name) then Target := Score.Tracks[TrackPos].Name;
  if Target = '' then Target := 'pad';
  IsHere := TrackPosOf(Score, Target) >= 0;
  RampEdit := NoEdit;
  SweepEdit := NoEdit;
  if IsHere then
  begin
    RampEdit := EditOf(Format('volume ramp on %s through the %s', [Target, Name]), TJSONArray.Create([SynthSetOp('tracks.' + Target +
      '.sections.' + Name + '.volume', TJSONObject.Create(['from', -6, 'to', 0]))]));
    SweepEdit := EditOf(Format('filter sweep on %s through the %s', [Target, Name]), TJSONArray.Create([SynthSetOp('tracks.' + Target +
      '.sections.' + Name + '.lowpass', TJSONObject.Create(['from', 800, 'to', 4000]))]));
  end;
  AddFix(Result, Format('a volume ramp: `"%s": {"sections": {"%s": {"volume": {"from": -6, "to": 0}}}}`', [Target, Name]),
    [RampEdit]);
  AddFix(Result, Format('or open a filter through it: `"%s": {"sections": {"%s": {"lowpass": {"from": 800, "to": 4000}}}}`',
    [Target, Name]), [SweepEdit]);
  MidPos := (FirstPos + EndPos) div 2;
  Top := TopTracks(Stems, cbAll, MidPos, EndPos);
  Riser := -1;
  BestShare := 0;
  for TrackPos := 0 to High(Score.Tracks) do
    if (Score.Tracks[TrackPos].Instrument.Name = 'riser') and Plays(Score, Score.Tracks[TrackPos], Name) then
      if (Riser < 0) or (ShareOf(TrackPos) > BestShare) then
      begin
        Riser := TrackPos;
        BestShare := ShareOf(TrackPos);
      end;
  if Riser < 0 then
  begin
    // A new track named riser, else riser_2, riser_3, ...
    NewName := 'riser';
    NewPos := 2;
    while (TrackPosOf(Score, NewName) >= 0) and (NewPos < 100) do
    begin
      NewName := 'riser_' + IntToStr(NewPos);
      Inc(NewPos);
    end;
    AddFix(Result, Format('or a riser in its last bars: `"riser": {"instrument": "riser", "only": ["%s"], "steps": ' +
      '". | . | x | -"}` (at `"volume": 6` or more: at its normal level a riser is felt more than it is measured)', [Name]),
      [EditOf(Format('add a riser (%s) in the %s''s last bars at volume 6', [NewName, Name]), TJSONArray.Create([
      SynthSetOp('tracks.' + NewName, TJSONObject.Create(['instrument', 'riser', 'only', TJSONArray.Create([Name]),
      'steps', '. | . | x | -', 'volume', 6]))]))]);
    Exit;
  end;
  Share := BestShare;
  if (Share < csRiserShare) and (Share > 0) then
  begin
    Under := -10 * Log10(Share / (1 - Share));
    RaiseDb := Min(csMaxCutDb, Ceil(10 * Log10(csRiserShare * (1 - Share) / ((1 - csRiserShare) * Share))));
    Raised := '';
    if RaiseDb >= csMaxCutDb then Raised := ', and still use a ramp or a sweep';
    AddFix(Result, Format('or raise the riser: `%s` sits %s dB under the rest of the %s''s second half, too quiet to make ' +
      'it build (at its normal level a riser is a hint): %s%s', [Score.Tracks[Riser].Name, SynthFixedText(Under, 0), Name,
      VolumeText(Score, Score.Tracks[Riser], [Name], RaiseDb), Raised]), [VolumeEdit(Score, [Riser], [Name], RaiseDb)]);
  end
  else
    AddFix(Result, Format('the riser `%s` is %s %% of the second half: let it start earlier (more bars held) or rise ' +
      'higher (`"settings": {"high": 5000}`)', [Score.Tracks[Riser].Name, SynthFixedText(100 * Share, 0)]), []);
end;

// ----- tempo words ----------------------------------------------------------------------------------

function SynthTempoWords(HasHeard: boolean; Heard, Written: Double; out Level: TSynthCheckLevel): string;
var
  RatioPos: integer;
  Why: string;
begin
  Level := sclOk;
  if not HasHeard then
  begin
    Result := 'no steady beat heard';
    if Written <> 0 then
      Result := Result + Format(' (the score says %s BPM: its beat is soft or sparse; fine for a calm bed)', [SynthShortText(Written)]);
    Exit;
  end;
  if Written = 0 then Exit(Format('heard %s BPM', [SynthFixedText(Heard, 1)]));
  for RatioPos := 0 to High(csTempoRatios) do
    if Abs(Heard / (Written * csTempoRatios[RatioPos]) - 1) <= 0.02 then
    begin
      if RatioPos = 0 then Exit(Format('heard %s BPM, as the score''s %s', [SynthFixedText(Heard, 1), SynthShortText(Written)]));
      if RatioPos >= 3 then
        Why := 'accents or figures grouped in threes, such as 3+3+2, make the onsets repeat in threes'
      else
        Why := 'the same beat counted twice as fast or slow';
      Exit(Format('heard %s BPM = %s of the score''s %s (%s; the same beat, fine)', [SynthFixedText(Heard, 1),
        csTempoRatioNames[RatioPos], SynthShortText(Written), Why]));
    end;
  Level := sclNote;
  Result := Format('heard %s BPM, not the score''s %s or a simple ratio of it', [SynthFixedText(Heard, 1), SynthShortText(Written)]);
end;

// ----- the check ------------------------------------------------------------------------------------

procedure AddFinding(var Report: TSynthCheckReport; const Topic: string; Level: TSynthCheckLevel; const Text: string;
  const Advice: TCheckAdvice); overload;
begin
  SetLength(Report.Findings, Length(Report.Findings) + 1);
  Report.Findings[High(Report.Findings)].Topic := Topic;
  Report.Findings[High(Report.Findings)].Level := Level;
  Report.Findings[High(Report.Findings)].Text := Text;
  Report.Findings[High(Report.Findings)].Fixes := Advice.Fixes;
  Report.Findings[High(Report.Findings)].Edits := Advice.Edits;
end;

// A finding whose advice has no edits.
procedure AddFinding(var Report: TSynthCheckReport; const Topic: string; Level: TSynthCheckLevel; const Text: string;
  const Fixes: TStringArray); overload;
var
  Advice: TCheckAdvice;
begin
  Advice := Default(TCheckAdvice);
  Advice.Fixes := Fixes;
  AddFinding(Report, Topic, Level, Text, Advice);
end;

{ Under each chord the pitched track that fits it worst (check.py _chord_fits, its minimum over the
  chords): False when no chord has an audible pitched part. }
function WorstChordFit(const Score: TSynthScore; Stems: TCheckStems; out TrackPos: integer; out Share: Double;
  out Where, ChordName: string; out OffNotes, ChordNotes: TStringArray): boolean;
var
  SlotPos, PitchClass, CandidatePos, NotePos, Best, PickPos, SortPos: integer;
  Slot: TSynthChordSlot;
  Allowed: array[0..11] of boolean;
  Scale: TSynthIntegerArray;
  Total, Sum, OffSum, Fit, SlotShare: Double;
  SlotTrack: integer;
  Power: TChroma;
  Off: array of integer;
  Swap: integer;
  Flats: boolean;
begin
  Result := False;
  TrackPos := -1;
  Share := 0;
  for SlotPos := 0 to High(Stems.Slots) do
  begin
    Slot := Score.Sections[Stems.Slots[SlotPos].SectionPos].Chords[Stems.Slots[SlotPos].SlotPos];
    for PitchClass := 0 to 11 do Allowed[PitchClass] := False;
    Scale := SynthKeyScale(Slot.Key);
    for NotePos := 0 to High(Scale) do Allowed[SynthFloorMod(Scale[NotePos], 12)] := True;
    for NotePos := 0 to High(Slot.Chord.Intervals) do
      Allowed[SynthFloorMod(Slot.Chord.Root + Slot.Chord.Intervals[NotePos], 12)] := True;
    Allowed[SynthFloorMod(Slot.Chord.Bass, 12)] := True;
    for NotePos := 0 to High(Slot.Notes) do Allowed[SynthFloorMod(Slot.Notes[NotePos], 12)] := True;
    if Slot.BassNote >= 0 then Allowed[SynthFloorMod(Slot.BassNote, 12)] := True;
    Total := 0;
    for CandidatePos := 0 to High(Stems.ChordPower) do
      if Length(Stems.ChordPower[CandidatePos]) > 0 then Total := Total + ChromaSum(Stems.ChordPower[CandidatePos][SlotPos]);
    if Total = 0 then Total := 1e-30;
    // min over (share, name) tuples.
    SlotTrack := -1;
    SlotShare := 1.0;
    for CandidatePos := 0 to High(Stems.ChordPower) do
    begin
      if Length(Stems.ChordPower[CandidatePos]) = 0 then Continue;
      Power := Stems.ChordPower[CandidatePos][SlotPos];
      Sum := ChromaSum(Power);
      if Sum < csChordTrackShare * Total then Continue;
      OffSum := 0;
      for PitchClass := 0 to 11 do
        if not Allowed[PitchClass] then OffSum := OffSum + Power[PitchClass];
      Fit := 1 - OffSum / Sum;
      if (SlotTrack < 0) or (Fit < SlotShare) or ((Fit = SlotShare) and
        (Score.Tracks[CandidatePos].Name < Score.Tracks[SlotTrack].Name)) then
      begin
        SlotTrack := CandidatePos;
        SlotShare := Fit;
      end;
    end;
    if SlotTrack < 0 then Continue;
    // The clash is the slot whose worst track has the lowest share (min over the chords, first wins).
    if Result and (SlotShare >= Share) then Continue;
    Result := True;
    TrackPos := SlotTrack;
    Share := SlotShare;
    ChordName := Slot.Chord.Name;
    Where := Format('bar %d (%s)', [Slot.Start div Score.Bar + 1, Score.Sections[Stems.Slots[SlotPos].SectionPos].Name]);
    Flats := SynthKeyFlats(Slot.Key);
    Power := Stems.ChordPower[SlotTrack][SlotPos];
    Sum := ChromaSum(Power);
    Off := nil;
    for PitchClass := 0 to 11 do
      if not Allowed[PitchClass] then
      begin
        SetLength(Off, Length(Off) + 1);
        Off[High(Off)] := PitchClass;
      end;
    // sorted(off, key=-power[p]): stable, loudest first.
    for SortPos := 1 to High(Off) do
    begin
      PickPos := SortPos;
      while (PickPos > 0) and (Power[Off[PickPos - 1]] < Power[Off[PickPos]]) do
      begin
        Swap := Off[PickPos];
        Off[PickPos] := Off[PickPos - 1];
        Off[PickPos - 1] := Swap;
        Dec(PickPos);
      end;
    end;
    OffNotes := nil;
    for Best := 0 to Min(2, High(Off)) do
      if Power[Off[Best]] > 0.05 * Sum then
        AddText(OffNotes, Copy(SynthNoteName(60 + Off[Best], Flats), 1, Length(SynthNoteName(60 + Off[Best], Flats)) - 1));
    ChordNotes := nil;
    for NotePos := 0 to High(Slot.Chord.Intervals) do
    begin
      PitchClass := SynthFloorMod(Slot.Chord.Root + Slot.Chord.Intervals[NotePos], 12);
      AddText(ChordNotes, Copy(SynthNoteName(60 + PitchClass, Flats), 1, Length(SynthNoteName(60 + PitchClass, Flats)) - 1));
    end;
  end;
end;

// The finished render is being measured (Fraction of it); False from the caller cancels.
procedure CheckingProgress(const Options: TSynthRenderOptions; TrackCount: integer; Fraction: Double);
var
  Progress: TSynthRenderProgress;
begin
  if not Assigned(Options.OnProgress) then Exit;
  Progress := Default(TSynthRenderProgress);
  Progress.TrackPos := TrackCount;
  Progress.TrackCount := TrackCount;
  Progress.Fraction := Fraction;
  Progress.IsChecking := True;
  if not Options.OnProgress(Progress) then raise ESynthRenderCancelled.Create('The check was cancelled.');
end;

// Runs of three or more samples at full scale (|x| >= 0.999) in any channel (check.py _clipped_runs).
function ClippedRunCount(const Channels: TSynthChannels): integer;
var
  ChannelPos, SamplePos, RunLength: integer;
begin
  Result := 0;
  for ChannelPos := 0 to High(Channels) do
  begin
    RunLength := 0;
    for SamplePos := 0 to High(Channels[ChannelPos]) + 1 do
      if (SamplePos <= High(Channels[ChannelPos])) and (Abs(Channels[ChannelPos][SamplePos]) >= 0.999) then Inc(RunLength)
      else
      begin
        if RunLength >= 3 then Inc(Result);
        RunLength := 0;
      end;
  end;
end;

// Seconds as check.py _clock: 0:04.0.
function ClockText(Seconds: Double): string;
var
  Minutes: Int64;
begin
  Minutes := Floor(Seconds / 60);
  Result := SynthFixedText(Seconds - 60 * Minutes, 1);
  if Length(Result) < 4 then Result := StringOfChar('0', 4 - Length(Result)) + Result;
  Result := IntToStr(Minutes) + ':' + Result;
end;

// Bars First..Last (0-based) in words; IsAudio: as the clock times of 2 s blocks (check.py _span_words).
function SpanWordsOf(First, Last: integer; Bar: Int64; IsAudio: boolean): string;
begin
  if not IsAudio then Exit(SpanWords(First, Last));
  Result := ClockText(First * Bar / csSynthRate) + '-' + ClockText((Last + 1) * Bar / csSynthRate);
end;

{ check.py _analyse: measures X, the piece at -28 LUFS in bars of Bar samples, frames every Hop samples, into
  Result. Stems nil: an audio file (Original: its samples as read; Measured: no sections or tracks). }
procedure AnalyseMix(var Result: TSynthCheckReport; const Measured: TSynthScore; Stems: TCheckStems;
  const X, Original: TSynthChannels; Bar: Int64; Hop: integer; const Options: TSynthRenderOptions);
var
  SectionPos, TrackPos, BarPos, BarCount, FramePos, RowPos, OtherPos, RangePos: integer;
  SampleCount, FirstPos, EndPos, MidPos: Int64;
  Total, Ref, Gain2, Brighter, MixPeak, InKeyWeight, InKeyCount, WorstShare, ShareInKey, Mean: Double;
  Mono, KPower, ShortLevels, Kept, BarVoice, BarAll, BarHighs, BarSum, BarCountOf: TSynthSignal;
  Frames: TCheckFrames;
  Band: TCheckBand;
  Level: TSynthCheckLevel;
  Words, Where, WorstName, BeforeName, ChordWhere, ChordName: string;
  Fixes, Drums, OffNotes, ChordNotes, KeyNames, Warnings: TStringArray;
  LoudBars: array of integer;
  Firsts, Lasts: TSynthIndexArray;
  Spans: array of TSectionSpan;
  Profile, PartProfile: TChroma;
  Fits: TSynthSignal;
  Best, ClashTrack, BeforePos, PeakPos: integer;
  WorstKey: TSynthKey;
  HasClash, Lifted: boolean;
  BandTotals: array[TCheckBand] of Double;
  Analysis: TCheckAnalysis;
  Threads: TNeuralThreadList;
  ThreadCount: integer;
  Row: TSynthCheckSection;
  NotePos: integer;
  Scale: TSynthIntegerArray;
  IsStopped: boolean;
  Advice: TCheckAdvice;
  IsAudio: boolean;
  StretchWord: string;
begin
  SampleCount := Length(X[0]);
  IsAudio := Stems = nil;
  if IsAudio then StretchWord := 'stretch' else StretchWord := 'bar';
  Analysis := TCheckAnalysis.Create;
  try
      BarCount := Max(1, Ceil(SampleCount / Bar));
      Mono := MonoOf(X, 0, SampleCount);
      Analysis.X := X;
      Analysis.Mono := Mono;
      Analysis.Loop := Measured.Loop;
      Analysis.Hop := Hop;
      if (Stems <> nil) and (Stems.Pitched <> nil) then Analysis.ChromaSource := Stems.Pitched else Analysis.ChromaSource := X;
      SetLength(Analysis.SectionFirsts, Length(Measured.Sections));
      SetLength(Analysis.SectionEnds, Length(Measured.Sections));
      for SectionPos := 0 to High(Measured.Sections) do
      begin
        Analysis.SectionFirsts[SectionPos] := Measured.Sections[SectionPos].FirstBar * Bar;
        Analysis.SectionEnds[SectionPos] := Min(SampleCount, (Measured.Sections[SectionPos].FirstBar +
          Measured.Sections[SectionPos].Bars) * Bar);
      end;
      SetLength(Analysis.SectionChroma, Length(Measured.Sections));
      SetLength(Analysis.HasSectionChroma, Length(Measured.Sections));
      SetLength(Analysis.ChannelPower, Length(X));
      SetLength(Analysis.ChannelPeaks, Length(X));
      // This thread takes tasks too and asks the caller between them; ThreadCount - 1 helpers.
      ThreadCount := Max(1, Min(Options.ThreadCount, Analysis.TaskCount));
      Threads := nil;
      IsStopped := False;
      try
        if ThreadCount > 1 then
        begin
          Threads := TNeuralThreadList.Create(ThreadCount - 1);
          Threads.StartEngine;
          Threads.StartProc(@Analysis.RunTasks, False);
        end;
        repeat
          RowPos := NeuralAtomicIncrement(Analysis.NextTask) - 1;
          if RowPos >= Analysis.TaskCount then Break;
          try
            Analysis.RunTask(RowPos);
          finally
            NeuralAtomicIncrement(Analysis.DoneCount);
          end;
          try
            CheckingProgress(Options, Length(Measured.Tracks), NeuralAtomicRead(Analysis.DoneCount) / Analysis.TaskCount);
          except
            on ESynthRenderCancelled do IsStopped := True;
          end;
        until IsStopped;
        while (not IsStopped) and (NeuralAtomicRead(Analysis.DoneCount) < Analysis.TaskCount) do
        begin
          Sleep(20);
          try
            CheckingProgress(Options, Length(Measured.Tracks), NeuralAtomicRead(Analysis.DoneCount) / Analysis.TaskCount);
          except
            on ESynthRenderCancelled do IsStopped := True;
          end;
        end;
        if IsStopped then NeuralAtomicExchange(Analysis.Cancelled, 1);
      finally
        if Threads <> nil then
        begin
          try
            Threads.WaitForProc;
          finally
            Threads.Free;
          end;
        end;
      end;
      if IsStopped then raise ESynthRenderCancelled.Create('The check was cancelled.');
      Frames := Analysis.Frames;
      Result.Spectrogram.Rows := csSynthSpectrogramRows;
      Result.Spectrogram.Columns := Length(Frames.Centres);
      Result.Spectrogram.Hop := Hop;
      Result.Spectrogram.Db := Frames.Image;
      Total := BandSum(Frames, cbAll);
      if Total = 0 then Total := 1e-30;
      // Loudness, steadiness, peaks.
      KPower := Analysis.ChannelPower[0];
      for RowPos := 1 to High(Analysis.ChannelPower) do
        for FramePos := 0 to High(KPower) do KPower[FramePos] := KPower[FramePos] + Analysis.ChannelPower[RowPos][FramePos];
      with Result.Facts do
      begin
        Lufs := Gated(KPower, 0, SampleCount);
        ShortLevels := ShortTerm(KPower, Measured.Loop);
        Kept := nil;
        for RowPos := 0 to High(ShortLevels) do
          if ShortLevels[RowPos] > -70 then
          begin
            SetLength(Kept, Length(Kept) + 1);
            Kept[High(Kept)] := ShortLevels[RowPos];
          end;
        if Kept = nil then Kept := ShortLevels;
        ShortTermP10 := SynthQuantile(Kept, 0.10);
        ShortTermP95 := SynthQuantile(Kept, 0.95);
        SteadinessDb := ShortTermP95 - ShortTermP10;
        TruePeak := 20 * Log10(Max(MaxValue(Analysis.ChannelPeaks), 1e-12));
        PeakToLoudnessDb := TruePeak - Lufs;
      end;
      Spans := nil;
      for SectionPos := 0 to High(Measured.Sections) do
      begin
        SetLength(Spans, SectionPos + 1);
        Spans[SectionPos].Name := Measured.Sections[SectionPos].Name;
        Spans[SectionPos].FirstBar := Measured.Sections[SectionPos].FirstBar;
        Spans[SectionPos].Bars := Measured.Sections[SectionPos].Bars;
        Spans[SectionPos].Key := Measured.Sections[SectionPos].Key;
        Row := Default(TSynthCheckSection);
        FirstPos := Spans[SectionPos].FirstBar * Bar;
        EndPos := Min(SampleCount, (Spans[SectionPos].FirstBar + Spans[SectionPos].Bars) * Bar);
        MidPos := (FirstPos + EndPos) div 2;
        Row.Name := Spans[SectionPos].Name;
        Row.FirstBar := Spans[SectionPos].FirstBar + 1;
        Row.Bars := Spans[SectionPos].Bars;
        Row.Start := FirstPos / csSynthRate;
        Row.KeyName := Spans[SectionPos].Key.Name;
        Row.Lufs := Gated(KPower, FirstPos, EndPos);
        Row.BrightDb := BandLevel(Frames, cbBright, FirstPos, EndPos);
        if Row.Bars >= 2 then
        begin
          Row.HasHalves := True;
          Row.FirstHalfLufs := Gated(KPower, FirstPos, MidPos);
          Row.SecondHalfLufs := Gated(KPower, MidPos, EndPos);
          Row.BrighterDb := BandLevel(Frames, cbBright, MidPos, EndPos) - BandLevel(Frames, cbBright, FirstPos, MidPos);
        end;
        SetLength(Result.Sections, SectionPos + 1);
        Result.Sections[SectionPos] := Row;
      end;
      with Result.Facts do
      begin
        if IsAudio then
          AddFinding(Result, 'loudness', sclOk, Format('the file is %s LUFS; the check measures it at -28 LUFS, the level ' +
            'Synth renders music at', [SynthFixedText(FileLufs, 1)]), nil)
        else
          AddFinding(Result, 'loudness', sclOk, Format('%s LUFS integrated (Synth renders music at -28 LUFS)',
            [SynthFixedText(Lufs, 1)]), nil);
        if SteadinessDb > csLimitSteadinessDb then
          AddFinding(Result, 'steadiness', sclFix, Format('the 3 s loudness swings %s dB (10th to 95th percentile; limit %s): ' +
            'under a voice the quiet parts vanish and the loud ones push', [SynthFixedText(SteadinessDb, 1), SynthShortText(csLimitSteadinessDb)]),
            SteadyFixes(Measured, Result.Sections))
        else
          AddFinding(Result, 'steadiness', sclOk, Format('the 3 s loudness stays within %s dB (10th to 95th percentile)',
            [SynthFixedText(SteadinessDb, 1)]), nil);
        if PeakToLoudnessDb > csLimitPlrDb then
          AddFinding(Result, 'peaks', sclFix, Format('true peak %s dBTP, %s dB over the loudness (limit %s): single hits jump ' +
            'out of the bed and the video''s limiter will press on them', [SynthFixedText(TruePeak, 1), SynthFixedText(PeakToLoudnessDb, 1),
            SynthShortText(csLimitPlrDb)]), PeakFixes(Measured, Stems, PeakToLoudnessDb))
        else
          AddFinding(Result, 'peaks', sclOk, Format('true peak %s dBTP, %s dB over the loudness', [SynthFixedText(TruePeak, 1),
            SynthFixedText(PeakToLoudnessDb, 1)]), nil);
        if IsAudio then
        begin
          HasClippedRuns := True;
          ClippedRuns := ClippedRunCount(Original);
          if ClippedRuns > 0 then
          begin
            if ClippedRuns > 1 then Words := 's' else Words := '';
            Fixes := nil;
            AddText(Fixes, 'export it again with 1-2 dB of headroom');
            AddFinding(Result, 'clipping', sclFix, Format('%d run%s of samples at full scale: the file was clipped when it was ' +
              'made (turning it down to -28 LUFS cannot undo clipping)', [ClippedRuns, Words]), Fixes);
          end
          else AddFinding(Result, 'clipping', sclOk, 'no clipping', nil);
        end;
        // Tempo.
        HasTempoHeard := Analysis.HasTempo;
        TempoHeard := Analysis.Tempo;
        Words := SynthTempoWords(HasTempoHeard, TempoHeard, Measured.Tempo, Level);
        Fixes := nil;
        if Level = sclNote then
        begin
          Drums := nil;
          for TrackPos := 0 to High(Measured.Tracks) do
            if IsDrumTrack(Measured.Tracks[TrackPos]) and (Length(Drums) < 3) then
              AddText(Drums, '`"' + Measured.Tracks[TrackPos].Name + '": {"steps": ...}`');
          if Drums <> nil then AddText(Fixes, 'check that the drums land on the beat (' + Joined(Drums, ', ') + ')');
        end;
        AddFinding(Result, 'tempo', Level, Words, Fixes);
        // Loop seam.
        if Measured.Loop and (SampleCount > csSynthRate) then
        begin
          HasSeamRatio := True;
          SeamRatio := SynthSeamRatio(X);
          if SeamRatio > csLimitSeamRatio then
            AddFinding(Result, 'loop seam', sclFix, Format('a click where the loop starts again: the sample step there is %s ' +
              'times the music''s own biggest steps', [SynthFixedText(SeamRatio, 1)]), SeamFixes(Measured, Stems))
          else
            AddFinding(Result, 'loop seam', sclOk, Format('clean: the step across it is %s of the music''s own biggest steps',
              [SynthFixedText(SeamRatio, 2)]), nil);
        end;
        // Voice range, bass, highs.
        VoiceShare := BandSum(Frames, cbVoice) / Total;
        BassShare := BandSum(Frames, cbBass) / Total;
        HighsDb := DbOf(BandSum(Frames, cbHighs) / Total);
        SetLength(BarSum, BarCount);
        SetLength(BarCountOf, BarCount);
        SetLength(BarVoice, BarCount);
        SetLength(BarAll, BarCount);
        SetLength(BarHighs, BarCount);
        for Band := cbVoice to cbAll do
        begin
          if not (Band in [cbVoice, cbHighs, cbAll]) then Continue;
          for BarPos := 0 to BarCount - 1 do
          begin
            BarSum[BarPos] := 0;
            BarCountOf[BarPos] := 0;
          end;
          for FramePos := 0 to High(Frames.Centres) do
          begin
            BarPos := Min(Frames.Centres[FramePos] div Bar, BarCount - 1);
            BarSum[BarPos] := BarSum[BarPos] + Frames.Bands[Band][FramePos];
            BarCountOf[BarPos] := BarCountOf[BarPos] + 1;
          end;
          for BarPos := 0 to BarCount - 1 do
          begin
            Mean := BarSum[BarPos] / Max(BarCountOf[BarPos], 1);
            case Band of
              cbVoice: BarVoice[BarPos] := Mean;
              cbHighs: BarHighs[BarPos] := Mean;
              cbAll: BarAll[BarPos] := Mean;
            end;
          end;
        end;
        for BarPos := 0 to BarCount - 1 do
        begin
          BarHighs[BarPos] := 10 * Log10(Max(BarHighs[BarPos] / Max(BarAll[BarPos], 1e-30), 1e-30));
          BarVoice[BarPos] := 10 * Log10(Max(BarVoice[BarPos], 1e-30));
        end;
        VoiceBarMaxDb := MaxValue(BarVoice);
        HighsBarMaxDb := MaxValue(BarHighs);
        LoudBars := nil;
        for BarPos := 0 to BarCount - 1 do
          if BarVoice[BarPos] > csLimitVoiceBarDb then
          begin
            SetLength(LoudBars, Length(LoudBars) + 1);
            LoudBars[High(LoudBars)] := BarPos;
          end;
        if (LoudBars <> nil) or (VoiceShare > csLimitVoiceShare) then
        begin
          BarRuns(LoudBars, Firsts, Lasts);
          Where := '';
          for RangePos := 0 to High(Firsts) do
          begin
            if RangePos > 0 then Where := Where + ', ';
            Where := Where + SpanWordsOf(Firsts[RangePos], Lasts[RangePos], Bar, IsAudio);
          end;
          if Where = '' then Where := 'throughout';
          if LoudBars = nil then
          begin
            SetLength(LoudBars, BarCount);
            for BarPos := 0 to BarCount - 1 do LoudBars[BarPos] := BarPos;
          end;
          AddFinding(Result, 'voice range', sclFix, Format('%s %% of the sound is in the voice''s range (300 Hz-3 kHz); it is ' +
            'loud there in %s (up to %s dB, limit %s): it will compete with the narration', [SynthFixedText(100 * VoiceShare, 0), Where,
            SynthFixedText(VoiceBarMaxDb, 1), SynthShortText(csLimitVoiceBarDb)]), VoiceFixes(Measured, Stems, LoudBars, BarVoice, Bar));
        end
        else
          AddFinding(Result, 'voice range', sclOk, Format('%s %% of the sound in 300 Hz-3 kHz, at most %s dB in a bar: ' +
            'room for the voice', [SynthFixedText(100 * VoiceShare, 0), SynthFixedText(VoiceBarMaxDb, 1)]), nil);
        if BassShare > csLimitBassShareHigh then
          AddFinding(Result, 'bass', sclFix, Format('%s %% of the power under 150 Hz (limit %s %%): boomy; the low end takes ' +
            'the level and the rest sounds far away', [SynthFixedText(100 * BassShare, 0), SynthFixedText(100 * csLimitBassShareHigh, 0)]),
            BandFixes(Measured, Stems, cbBass, ExcessForShare(BassShare, csLimitBassShareHigh)))
        else if BassShare < csLimitBassShareLow then
        begin
          Fixes := nil;
          if not IsAudio then
            AddText(Fixes, 'for more weight add a `sub` or a bass track, or a pad''s `"settings": {"sub": 0.3}`');
          AddFinding(Result, 'bass', sclNote, Format('only %s %% of the power under 150 Hz: light and thin (fine for a ' +
            'delicate bed)', [SynthFixedText(100 * BassShare, 1)]), Fixes);
        end
        else
          AddFinding(Result, 'bass', sclOk, Format('%s %% of the power under 150 Hz', [SynthFixedText(100 * BassShare, 0)]), nil);
        if (HighsDb > csLimitHighsDb) or (HighsBarMaxDb > csLimitHighsBarDb) then
          AddFinding(Result, 'highs', sclFix, Format('the highs (above 5 kHz) are %s dB under the whole, %s dB in the brightest ' +
            '%s (limits %s / %s): hiss and sizzle that tire the ear under a voice', [SynthFixedText(HighsDb, 1), SynthFixedText(HighsBarMaxDb, 1),
            StretchWord, SynthShortText(csLimitHighsDb), SynthShortText(csLimitHighsBarDb)]), BandFixes(Measured, Stems, cbHighs,
            Max(HighsDb - csLimitHighsDb, HighsBarMaxDb - csLimitHighsBarDb) + 0.5))
        else
          AddFinding(Result, 'highs', sclOk, Format('the highs (above 5 kHz) %s dB under the whole: smooth', [SynthFixedText(HighsDb, 1)]),
            nil);
        // Key.
        Profile := Analysis.Profile;
        KeyFits(Profile, Fits, KeyNames);
        Best := 0;
        for RowPos := 1 to High(Fits) do
          if Fits[RowPos] > Fits[Best] then Best := RowPos;
        KeyHeard := KeyNames[Best];
        KeyFit := Fits[Best];
        if IsAudio then
          AddFinding(Result, 'key', sclOk, Format('the pitches fit %s best (%s)', [KeyHeard, SynthFixedText(KeyFit, 2)]), nil)
        else
        begin
        InKeyWeight := 0;
        InKeyCount := 0;
        WorstShare := Infinity;
        WorstName := '';
        WorstKey := Measured.Key;
        for SectionPos := 0 to High(Spans) do
        begin
          if Analysis.HasSectionChroma[SectionPos] then PartProfile := Analysis.SectionChroma[SectionPos]
          else PartProfile := Profile;
          Scale := SynthKeyScale(Spans[SectionPos].Key);
          ShareInKey := 0;
          for NotePos := 0 to High(Scale) do ShareInKey := ShareInKey + PartProfile[Scale[NotePos]];
          InKeyWeight := InKeyWeight + ShareInKey * Spans[SectionPos].Bars;
          InKeyCount := InKeyCount + Spans[SectionPos].Bars;
          if ShareInKey < WorstShare then
          begin
            WorstShare := ShareInKey;
            WorstName := Spans[SectionPos].Name;
            WorstKey := Spans[SectionPos].Key;
          end;
        end;
        InKey := InKeyWeight / Max(InKeyCount, 1);
        HasClash := WorstChordFit(Measured, Stems, ClashTrack, InChordShare, ChordWhere, ChordName, OffNotes, ChordNotes);
        if HasClash then
        begin
          HasInChordMin := True;
          InChordTrack := Measured.Tracks[ClashTrack].Name;
          InChordWhere := ChordWhere;
          InChordChord := ChordName;
        end;
        if WorstShare < csLimitInKey then
        begin
          Where := '';
          if (WorstName <> '') and (Length(Spans) > 1) then Where := ' in the ' + WorstName;
          Fixes := nil;
          AddText(Fixes, 'check `"key"` (it sets the scale the degrees use) and the written notes (`E5`, `F#3`...) and chord ' +
            'names in `"progression"`');
          AddFinding(Result, 'key', sclFix, Format('only %s %% of the pitched sound%s is on %s''s notes (limit %s %%; it fits %s ' +
            'best): notes clash with the key', [SynthFixedText(100 * WorstShare, 0), Where, WorstKey.Name, SynthFixedText(100 * csLimitInKey, 0),
            KeyHeard]), Fixes);
        end
        else if HasClash and (InChordShare < csLimitInChord) then
        begin
          Fixes := nil;
          Words := '';
          if OffNotes <> nil then Words := ' (' + Joined(OffNotes, ', ') + ')';
          AddText(Fixes, Format('`%s` plays notes off it%s: check its notes there against %s (%s) and the key, or write degrees ' +
            '(1 3 5 8) that follow each chord', [InChordTrack, Words, InChordChord, Joined(ChordNotes, ', ')]));
          AddText(Fixes, 'or change that chord in `"progression"` to one that holds those notes');
          AddFinding(Result, 'key', sclFix, Format('under the %s at %s only %s %% of `%s` is on the key''s or the chord''s notes ' +
            '(limit %s %%; the piece as a whole: %s %% on the key''s notes): it clashes with the chord there', [InChordChord,
            InChordWhere, SynthFixedText(100 * InChordShare, 0), InChordTrack, SynthFixedText(100 * csLimitInChord, 0), SynthFixedText(100 * InKey, 0)]),
            Fixes);
        end
        else
        begin
          Words := Format('%s %% of the pitched sound on the key''s notes (the chroma fits %s best, %s)', [SynthFixedText(100 * InKey, 0),
            KeyHeard, SynthFixedText(KeyFit, 2)]);
          if HasClash then Words := Words + Format('; every part fits every chord (at least %s %%)', [SynthFixedText(100 * InChordShare, 0)]);
          AddFinding(Result, 'key', sclOk, Words, nil);
        end;
        end;
      end;
      // Sections: does the lift lift, does the build build?
      for RowPos := 0 to High(Result.Sections) do
      begin
        Row := Result.Sections[RowPos];
        if IsOneOf(Row.Name, csLiftNames) then
        begin
          if RowPos > 0 then BeforePos := RowPos - 1
          else if Measured.Loop and (Length(Result.Sections) > 1) then BeforePos := High(Result.Sections)
          else BeforePos := -1;
          if (BeforePos < 0) and (Length(Result.Sections) < 2) then Continue;
          if BeforePos >= 0 then
          begin
            Ref := Result.Sections[BeforePos].Lufs;
            Brighter := Row.BrightDb - Result.Sections[BeforePos].BrightDb;
            Words := 'the ' + Result.Sections[BeforePos].Name;
            if RowPos = 0 then Words := Words + ' (before it round the loop)';
          end
          else
          begin
            Ref := 0;
            Mean := 0;
            for OtherPos := 0 to High(Result.Sections) do
              if OtherPos <> RowPos then
              begin
                Ref := Ref + Result.Sections[OtherPos].Lufs;
                Mean := Mean + Result.Sections[OtherPos].BrightDb;
              end;
            Ref := Ref / (Length(Result.Sections) - 1);
            Brighter := Row.BrightDb - Mean / (Length(Result.Sections) - 1);
            Words := 'the rest';
          end;
          Gain2 := Row.Lufs - Ref;
          Result.Sections[RowPos].HasLift := True;
          Result.Sections[RowPos].LiftDb := Gain2;
          Result.Sections[RowPos].LiftBrighterDb := Brighter;
          if (Gain2 >= csLimitLiftDb) or (Brighter >= csLimitLiftBrightDb) then
            AddFinding(Result, 'sections', sclOk, Format('the %s lifts: %s dB louder and %s dB brighter than %s', [Row.Name,
              Signed(Gain2, 1), Signed(Brighter, 1), Words]), nil)
          else
          begin
            if BeforePos >= 0 then BeforeName := Result.Sections[BeforePos].Name else BeforeName := '';
            AddFinding(Result, 'sections', sclFix, Format('the %s does not lift: %s dB louder and %s dB brighter than %s (it ' +
              'should be %s dB louder or %s dB brighter)', [Row.Name, Signed(Gain2, 1), Signed(Brighter, 1), Words,
              SynthShortText(csLimitLiftDb), SynthShortText(csLimitLiftBrightDb)]), LiftFixes(Measured, Stems, Row.Name, BeforeName, Spans, Bar));
          end;
          // A lift after a quiet break passes against the break: it should still top what came before.
          PeakPos := -1;
          for OtherPos := 0 to RowPos - 1 do
            if (OtherPos <> BeforePos) and not IsOneOf(Result.Sections[OtherPos].Name, csLiftNames) then
              if (PeakPos < 0) or (Result.Sections[OtherPos].Lufs > Result.Sections[PeakPos].Lufs) then PeakPos := OtherPos;
          if (PeakPos >= 0) and (Result.Sections[PeakPos].Lufs - Row.Lufs >= csLimitLiftUnderDb) and
            (Result.Sections[PeakPos].BrightDb >= Row.BrightDb) then
          begin
            Lifted := Result.Findings[High(Result.Findings)].Level = sclOk;
            if Lifted then Advice := LiftFixes(Measured, Stems, Row.Name, Result.Sections[PeakPos].Name, Spans, Bar)
            else Advice := Default(TCheckAdvice);
            AddFinding(Result, 'sections', sclNote, Format('the %s is %s dB quieter than the %s before it, and no brighter: it ' +
              'may not feel like the high point', [Row.Name, SynthFixedText(Result.Sections[PeakPos].Lufs - Row.Lufs, 1),
              Result.Sections[PeakPos].Name]), Advice);
          end;
        end;
        if IsOneOf(Row.Name, csBuildNames) and Row.HasHalves then
        begin
          Gain2 := Row.SecondHalfLufs - Row.FirstHalfLufs;
          Result.Sections[RowPos].HasBuild := True;
          Result.Sections[RowPos].BuildDb := Gain2;
          if (Gain2 >= csLimitBuildDb) or (Row.BrighterDb >= csLimitBuildBrightDb) then
            AddFinding(Result, 'sections', sclOk, Format('the %s builds: its second half %s dB, %s dB brighter', [Row.Name,
              Signed(Gain2, 1), Signed(Row.BrighterDb, 1)]), nil)
          else
            AddFinding(Result, 'sections', sclFix, Format('the %s does not build: its second half %s dB, %s dB brighter (it should ' +
              'rise %s dB or brighten %s dB)', [Row.Name, Signed(Gain2, 1), Signed(Row.BrighterDb, 1), SynthShortText(csLimitBuildDb),
              SynthShortText(csLimitBuildBrightDb)]), BuildFixes(Measured, Stems, Row.Name, (Row.FirstBar - 1) * Bar,
              (Row.FirstBar - 1 + Row.Bars) * Bar));
        end;
      end;
      // Tracks.
      for Band := Low(TCheckBand) to High(TCheckBand) do
      begin
        BandTotals[Band] := 0;
        if Stems <> nil then
          for TrackPos := 0 to High(Stems.Frames) do BandTotals[Band] := BandTotals[Band] + BandSum(Stems.Frames[TrackPos], Band);
        if BandTotals[Band] = 0 then BandTotals[Band] := 1e-30;
      end;
      MixPeak := Max(Max(SynthPeak(X[0]), SynthPeak(X[1])), 1e-12);
      SetLength(Result.Tracks, Length(Measured.Tracks));
      for TrackPos := 0 to High(Measured.Tracks) do
        with Result.Tracks[TrackPos] do
        begin
          Name := Measured.Tracks[TrackPos].Name;
          InstrumentName := Measured.Tracks[TrackPos].Instrument.Name;
          AllShare := BandSum(Stems.Frames[TrackPos], cbAll) / BandTotals[cbAll];
          VoiceShare := BandSum(Stems.Frames[TrackPos], cbVoice) / BandTotals[cbVoice];
          BassShare := BandSum(Stems.Frames[TrackPos], cbBass) / BandTotals[cbBass];
          HighsShare := BandSum(Stems.Frames[TrackPos], cbHighs) / BandTotals[cbHighs];
          PeakDb := 20 * Log10(Max(Stems.Peaks[TrackPos], 1e-12) / MixPeak);
        end;
      Result.Facts.BarVoiceDb := BarVoice;
      SetLength(Result.Facts.BarLufs, BarCount);
      for BarPos := 0 to BarCount - 1 do
      begin
        FirstPos := BarPos * Bar;
        EndPos := Min(SampleCount, (BarPos + 1) * Bar);
        if EndPos <= FirstPos then Result.Facts.BarLufs[BarPos] := -300.0
        else
        begin
          Mean := 0;
          for RowPos := FirstPos to EndPos - 1 do Mean := Mean + KPower[RowPos];
          Result.Facts.BarLufs[BarPos] := -0.691 + DbOf(Mean / (EndPos - FirstPos));
        end;
      end;
      // The notes outside an instrument's written range.
      if IsAudio then Warnings := nil else Warnings := SynthRangeWarnings(Measured);
      if Warnings <> nil then
      begin
        Words := '';
        for RangePos := 0 to High(Warnings) do
        begin
          if RangePos > 0 then Words := Words + '; ';
          OtherPos := Pos('; they are played', Warnings[RangePos]);
          if OtherPos > 0 then Words := Words + Copy(Warnings[RangePos], 1, OtherPos - 1)
          else Words := Words + Warnings[RangePos];
        end;
        Fixes := nil;
        AddText(Fixes, 'they are played all the same; change the notes, the track''s octave or transpose, or the instrument');
        AddFinding(Result, 'range', sclNote, Words, Fixes);
      end;
      CheckingProgress(Options, Length(Measured.Tracks), 1);
  finally
    Analysis.Free;
  end;
end;

function SynthCheckScore(const Score: TSynthScore; const Options: TSynthRenderOptions;
  out Render: TSynthRender): TSynthCheckReport;
begin
  Result := SynthCheckScore(Score, Options, 0, Render);
end;

function SynthCheckScore(const Score: TSynthScore; const Options: TSynthRenderOptions; Hop: integer;
  out Render: TSynthRender): TSynthCheckReport;
var
  Measured: TSynthScore;
  Stems: TCheckStems;
  RenderOptions: TSynthRenderOptions;
  StartTick: QWord;
  SectionPos, SlotPos, TrackPos, FramePos: integer;
  SampleCount, Bar: Int64;
  Gain, MixPeak: Double;
  X: TSynthChannels;
  Band: TCheckBand;
  Words: string;
  SavedMask: TFPUExceptionMask;

  procedure AddScoreFacts;
  begin
    Result.Name := Measured.Title;
    if Result.Name = '' then Result.Name := ChangeFileExt(ExtractFileName(Measured.Origin), '');
    Result.Seconds := SampleCount / csSynthRate;
    Result.Loop := Measured.Loop;
    with Result.Facts do
    begin
      Title := Measured.Title;
      KeyName := Measured.Key.Name;
      Tempo := Measured.Tempo;
      TimeText := Format('%d/%d', [Measured.TimeBeats, Measured.TimeUnit]);
      Bars := SynthScoreBars(Measured);
    end;
  end;

begin
  Result := Default(TSynthCheckReport);
  StartTick := GetTickCount64;
  if Options.HasBars then Measured := SynthExcerptScore(Score, Options.Bars) else Measured := Score;
  SampleCount := SynthScoreSamples(Measured);
  Bar := Measured.Bar;
  Stems := TCheckStems.Create;
  try
    Stems.Score := Measured;
    if Hop > 0 then Stems.Hop := Hop else Stems.Hop := FrameHop(SampleCount / csSynthRate);
    Stems.Response := MasterResponse(Measured.Lowpass, Measured.Highpass);
    for SectionPos := 0 to High(Measured.Sections) do
      for SlotPos := 0 to High(Measured.Sections[SectionPos].Chords) do
        if Measured.Sections[SectionPos].Chords[SlotPos].Length >= csChordMinSeconds * csSynthRate then
        begin
          SetLength(Stems.Slots, Length(Stems.Slots) + 1);
          Stems.Slots[High(Stems.Slots)].SectionPos := SectionPos;
          Stems.Slots[High(Stems.Slots)].SlotPos := SlotPos;
          Stems.Slots[High(Stems.Slots)].Start := Measured.Sections[SectionPos].Chords[SlotPos].Start;
          Stems.Slots[High(Stems.Slots)].Stop := Measured.Sections[SectionPos].Chords[SlotPos].Start +
            Measured.Sections[SectionPos].Chords[SlotPos].Length;
        end;
    SetLength(Stems.Frames, Length(Measured.Tracks));
    SetLength(Stems.Peaks, Length(Measured.Tracks));
    SetLength(Stems.Seams, Length(Measured.Tracks));
    SetLength(Stems.IsPitched, Length(Measured.Tracks));
    SetLength(Stems.ChordPower, Length(Measured.Tracks));
    for TrackPos := 0 to High(Measured.Tracks) do Stems.IsPitched[TrackPos] := not IsDrumTrack(Measured.Tracks[TrackPos]);
    RenderOptions := Options;
    RenderOptions.OnTrackRendered := @Stems.MeasureTrack;
    RenderOptions.OnTrackStem := @Stems.SumPitched;
    Render := SynthRenderScore(Score, RenderOptions);
    CheckingProgress(Options, Length(Score.Tracks), 0);
    // The measured part (a one-shot's tails after it are not measured).
    MixPeak := 0;
    for TrackPos := 0 to High(Render.Channels) do
      for FramePos := 0 to Min(SampleCount, Length(Render.Channels[TrackPos])) - 1 do
        MixPeak := Max(MixPeak, Abs(Render.Channels[TrackPos][FramePos]));
    if MixPeak = 0 then
    begin
      // Nothing to measure: one finding, no numbers (null in JSON), no advice.
      AddScoreFacts;
      Result.Bar := Bar;
      with Result.Facts do
      begin
        Lufs := NegInfinity; ShortTermP10 := NaN; ShortTermP95 := NaN; SteadinessDb := NaN; TruePeak := NegInfinity;
        PeakToLoudnessDb := NaN; VoiceShare := NaN; VoiceBarMaxDb := NaN; BassShare := NaN; HighsDb := NaN;
        HighsBarMaxDb := NaN; KeyFit := NaN; InKey := NaN;
      end;
      if Options.HasBars then
        Words := Format('bars %d-%d are silent: no track sounds there', [Options.Bars.FirstBar + 1, Options.Bars.EndBar])
      else Words := 'the piece is silent: no track sounds';
      AddFinding(Result, 'silence', sclFix, Words, nil);
      Result.RenderSeconds := (GetTickCount64 - StartTick) / 1000;
      Result.TotalSeconds := Result.RenderSeconds;
      Exit;
    end;
    Gain := Render.Gain;
    for TrackPos := 0 to High(Stems.Frames) do
    begin
      for Band := Low(TCheckBand) to High(TCheckBand) do
        for FramePos := 0 to High(Stems.Frames[TrackPos].Bands[Band]) do
          Stems.Frames[TrackPos].Bands[Band][FramePos] := Stems.Frames[TrackPos].Bands[Band][FramePos] * Sqr(Gain);
      Stems.Peaks[TrackPos] := Stems.Peaks[TrackPos] * Gain;
    end;
    Result.RenderSeconds := (GetTickCount64 - StartTick) / 1000;
    // numpy's float rules from here: silence gives -inf and nan instead of an exception.
    SavedMask := SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
    try
      // The render's own arrays when they are the piece (only read here); a one-shot's tails cut off.
      if Length(Render.Channels[0]) = SampleCount then X := Render.Channels
      else
      begin
        SetLength(X, 2);
        for TrackPos := 0 to 1 do X[TrackPos] := Copy(Render.Channels[TrackPos], 0, SampleCount);
      end;
      AddScoreFacts;
      Result.Bar := Bar;
      AnalyseMix(Result, Measured, Stems, X, nil, Bar, Stems.Hop, Options);
    finally
      SetExceptionMask(SavedMask);
    end;
  finally
    Stems.Free;
  end;
  Result.TotalSeconds := (GetTickCount64 - StartTick) / 1000;
end;

function SynthCheckFrameHop(Seconds: Double): integer;
begin
  Result := FrameHop(Seconds);
end;

function SynthCheckAudio(const Samples: TSynthChannels; const Name: string; Hop, ThreadCount: integer;
  const OnProgress: TSynthRenderProgressEvent): TSynthCheckReport;
var
  X, Scaled: TSynthChannels;
  Fft: TSynthFFT;
  Level, Gain, Peak: Double;
  Measured: TSynthScore;
  Options: TSynthRenderOptions;
  StartTick: QWord;
  ChannelPos, SamplePos: integer;
  SavedMask: TFPUExceptionMask;
begin
  Result := Default(TSynthCheckReport);
  StartTick := GetTickCount64;
  // A mono file plays on both sides; a file of more channels: its first two (callers refuse more).
  SetLength(X, 2);
  X[0] := Samples[0];
  if Length(Samples) = 1 then X[1] := Samples[0] else X[1] := Samples[1];
  Result.Name := Name;
  Result.IsAudio := True;
  Result.Seconds := Length(X[0]) / csSynthRate;
  Result.Loop := True;
  Result.Bar := Round(csSynthCheckBlockSeconds * csSynthRate);
  if Hop <= 0 then Hop := FrameHop(Result.Seconds);
  Peak := Max(SynthPeak(X[0]), SynthPeak(X[1]));
  if Peak = 0 then
  begin
    // As a silent score: one finding, no numbers (null in JSON), no advice (check.py measures -inf here).
    with Result.Facts do
    begin
      Lufs := NegInfinity; ShortTermP10 := NaN; ShortTermP95 := NaN; SteadinessDb := NaN; TruePeak := NegInfinity;
      PeakToLoudnessDb := NaN; VoiceShare := NaN; VoiceBarMaxDb := NaN; BassShare := NaN; HighsDb := NaN;
      HighsBarMaxDb := NaN; KeyFit := NaN; InKey := NaN; FileLufs := NegInfinity;
    end;
    AddFinding(Result, 'silence', sclFix, 'the file is silent: no sample above zero', nil);
    Result.TotalSeconds := (GetTickCount64 - StartTick) / 1000;
    Exit;
  end;
  SavedMask := SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  try
    Fft := Default(TSynthFFT);
    try
      Level := SynthIntegratedLoudness(Fft, X);
    finally
      SynthFFTRelease(Fft);
    end;
    // Measured as a video plays it, at -28 LUFS (a file under 400 ms: as it is).
    Scaled := X;
    if not IsInfinite(Level) and not IsNan(Level) then
    begin
      Gain := Power(10, (csSynthMusicLufs - Level) / 20);
      SetLength(Scaled, 2);
      for ChannelPos := 0 to 1 do
      begin
        SetLength(Scaled[ChannelPos], Length(X[ChannelPos]));
        for SamplePos := 0 to High(X[ChannelPos]) do Scaled[ChannelPos][SamplePos] := X[ChannelPos][SamplePos] * Gain;
      end;
    end;
    Result.Facts.FileLufs := Level;
    Measured := Default(TSynthScore);
    Measured.Loop := True;
    Options := SynthDefaultRenderOptions;
    Options.ThreadCount := ThreadCount;
    Options.OnProgress := OnProgress;
    AnalyseMix(Result, Measured, nil, Scaled, X, Result.Bar, Hop, Options);
  finally
    SetExceptionMask(SavedMask);
  end;
  Result.TotalSeconds := (GetTickCount64 - StartTick) / 1000;
end;

{ Places cut off flat at full scale (in both channels at once: one place): 3 samples or more within SampleStep of the first, where
  the wave came or left steeply (the round top of an uncut wave: at most 22 steps in the 2 samples beside them). }
function FlatTopCount(const Channels: TSynthChannels; SampleStep: Double): integer;
const
  csLeastSamples = 3;
  csEdgeSteps = 24;
var
  ChannelPos, FirstPos, EndPos, SamplePos: integer;
  X: TSynthSignal;
  Top: Double;
  IsFlat: array of boolean;
  IsKnownPlace: boolean;
begin
  Result := 0;
  IsFlat := nil;
  SetLength(IsFlat, Length(Channels[0]));
  for ChannelPos := 0 to High(Channels) do
  begin
    X := Channels[ChannelPos];
    FirstPos := 0;
    while FirstPos < Length(X) do
    begin
      Top := X[FirstPos];
      EndPos := FirstPos + 1;
      if Abs(Top) >= 0.999 - SampleStep then
      begin
        // 1.01: the difference of two neighbouring steps, rounded.
        while (EndPos < Length(X)) and (Abs(X[EndPos] - Top) <= 1.01 * SampleStep) do Inc(EndPos);
        if (EndPos - FirstPos >= csLeastSamples) and
          (((FirstPos > 1) and (Abs(X[FirstPos - 2] - Top) > csEdgeSteps * SampleStep)) or
          ((EndPos < High(X)) and (Abs(X[EndPos + 1] - Top) > csEdgeSteps * SampleStep))) then
        begin
          IsKnownPlace := False;
          for SamplePos := FirstPos to EndPos - 1 do
          begin
            IsKnownPlace := IsKnownPlace or IsFlat[SamplePos];
            IsFlat[SamplePos] := True;
          end;
          if not IsKnownPlace then Inc(Result);
        end;
      end;
      FirstPos := EndPos;
    end;
  end;
end;

// MeasureFrames of each channel, their powers averaged (a mix to mono would lose what differs between them).
function MeasureChannelFrames(var Fft: TSynthFFT; const Channels: TSynthChannels; Hop: integer;
  WithImage: boolean): TCheckFrames;
var
  ChannelPos, FramePos, CellPos: integer;
  Band: TCheckBand;
  Other: TCheckFrames;
  Cells: TSynthSignal;
begin
  Result := MeasureFrames(Fft, Channels[0], False, Hop, nil, WithImage);
  if Length(Channels) = 1 then Exit;
  SetLength(Cells, Length(Result.Image));
  for CellPos := 0 to High(Cells) do Cells[CellPos] := Power(10, Result.Image[CellPos] / 10);
  for ChannelPos := 1 to High(Channels) do
  begin
    Other := MeasureFrames(Fft, Channels[ChannelPos], False, Hop, nil, WithImage);
    for Band := Low(TCheckBand) to High(TCheckBand) do
      for FramePos := 0 to High(Result.Centres) do
        Result.Bands[Band][FramePos] := Result.Bands[Band][FramePos] + Other.Bands[Band][FramePos];
    for CellPos := 0 to High(Cells) do Cells[CellPos] := Cells[CellPos] + Power(10, Other.Image[CellPos] / 10);
  end;
  for Band := Low(TCheckBand) to High(TCheckBand) do
    for FramePos := 0 to High(Result.Centres) do
      Result.Bands[Band][FramePos] := Result.Bands[Band][FramePos] / Length(Channels);
  for CellPos := 0 to High(Cells) do Result.Image[CellPos] := DbOf(Cells[CellPos] / Length(Channels));
end;

procedure SynthMeasureRecordingLevels(var Samples: TSynthChannels; SampleRate: integer; out LoudnessLufs, TruePeakDb: Double;
  const OnProgress: TSynthRenderProgressEvent; StepsAfter: integer);
var
  X: TSynthChannels;
  Options: TSynthRenderOptions;
  ChannelPos, StepPos, StepCount: integer;
  Peak: Double;
  SavedMask: TFPUExceptionMask;

  procedure StepDone;
  begin
    Inc(StepPos);
    CheckingProgress(Options, 0, StepPos / StepCount);
  end;

begin
  LoudnessLufs := NegInfinity;
  TruePeakDb := NegInfinity;
  Options := SynthDefaultRenderOptions;
  Options.OnProgress := OnProgress;
  StepPos := 0;
  StepCount := 2 * Length(Samples) + 1 + StepsAfter;
  SavedMask := SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  try
    Peak := 0;
    for ChannelPos := 0 to High(Samples) do Peak := Max(Peak, SynthPeak(Samples[ChannelPos]));
    if Peak = 0 then Exit;
    SetLength(X, 1);
    for ChannelPos := 0 to High(Samples) do
    begin
      X[0] := Samples[ChannelPos];
      // At the recording's own rate: resampling changes peaks.
      Peak := Max(Peak, SynthTruePeak(X));
      StepDone;
      if SampleRate <> csSynthRate then Samples[ChannelPos] := SynthResample(X[0], SampleRate, csSynthRate);
      StepDone;
    end;
    TruePeakDb := 20 * Log10(Peak);
    SetLength(X, 2);
    X[0] := Samples[0];
    X[1] := Samples[High(Samples)];
    LoudnessLufs := SynthRecordingLoudness(X);
    StepDone;
  finally
    SetExceptionMask(SavedMask);
  end;
end;

function SynthCheckRecording(var Samples: TSynthChannels; SampleRate: integer; SampleStep: Double;
  const OnProgress: TSynthRenderProgressEvent): TSynthCheckReport;
const
  // Every sample counts equally: frames a quarter of their length apart.
  csMeasureHop = csFrameSize div 4;
  // A short recording's picture has at least this many columns.
  csLeastColumns = 800;
  // Under this mean power there is no sound to share out; under this level no highs (16-bit noise).
  csNoPower = 1e-14;
  csNoHighsDb = -90.0;
  // The resampling of a lower rate leaves traces above 5 kHz.
  csHighsLeastRate = 16000;
  // The steps after SynthMeasureRecordingLevels.
  csStepsAfterLevels = 2;
var
  Fft: TSynthFFT;
  Frames: TCheckFrames;
  Options: TSynthRenderOptions;
  StartTick: QWord;
  SampleCount, CellPos, BarPos, StepPos, StepCount: integer;
  Total, GainDb: Double;
  SavedMask: TFPUExceptionMask;

  procedure StepDone;
  begin
    Inc(StepPos);
    CheckingProgress(Options, 0, StepPos / StepCount);
  end;

begin
  Result := Default(TSynthCheckReport);
  StartTick := GetTickCount64;
  Result.IsAudio := True;
  Result.IsRecording := True;
  Result.Bar := Round(csSynthCheckBlockSeconds * csSynthRate);
  Options := SynthDefaultRenderOptions;
  Options.OnProgress := OnProgress;
  StepPos := 2 * Length(Samples) + 1;
  StepCount := StepPos + csStepsAfterLevels;
  Fft := Default(TSynthFFT);
  SavedMask := SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  try
    // Before the resampling: it changes flat tops.
    Result.Facts.ClippedRuns := FlatTopCount(Samples, SampleStep);
    SynthMeasureRecordingLevels(Samples, SampleRate, Result.Facts.FileLufs, Result.Facts.TruePeak, OnProgress, csStepsAfterLevels);
    if IsInfinite(Result.Facts.TruePeak) then Exit;
    Result.Facts.HasClippedRuns := True;
    SampleCount := Length(Samples[0]);
    Result.Seconds := SampleCount / csSynthRate;
    Frames := MeasureChannelFrames(Fft, Samples, csMeasureHop, False);
    StepDone;
    Total := BandSum(Frames, cbAll);
    if IsInfinite(Result.Facts.FileLufs) then
      GainDb := csSynthMusicLufs - DbOf(Total / Length(Frames.Centres))
    else
    begin
      GainDb := csSynthMusicLufs - Result.Facts.FileLufs;
      SetLength(Result.Facts.BarVoiceDb, Max(1, Ceil(SampleCount / Result.Bar)));
      for BarPos := 0 to High(Result.Facts.BarVoiceDb) do
        Result.Facts.BarVoiceDb[BarPos] := GainDb + BandLevel(Frames, cbVoice, BarPos * Result.Bar, (BarPos + 1) * Result.Bar);
    end;
    Result.Facts.VoiceShare := NaN;
    Result.Facts.BassShare := NaN;
    Result.Facts.HighsDb := NaN;
    if Total / Length(Frames.Centres) > csNoPower then
    begin
      Result.Facts.VoiceShare := BandSum(Frames, cbVoice) / Total;
      Result.Facts.BassShare := BandSum(Frames, cbBass) / Total;
      if SampleRate >= csHighsLeastRate then Result.Facts.HighsDb := DbOf(BandSum(Frames, cbHighs) / Total);
      if Result.Facts.HighsDb < csNoHighsDb then Result.Facts.HighsDb := NaN;
    end;
    Result.Spectrogram.Rows := csSynthSpectrogramRows;
    Result.Spectrogram.Hop := Min(FrameHop(Result.Seconds), Max(1, SampleCount div csLeastColumns));
    Frames := MeasureChannelFrames(Fft, Samples, Result.Spectrogram.Hop, True);
    Result.Spectrogram.Columns := Length(Frames.Centres);
    Result.Spectrogram.Db := Frames.Image;
    for CellPos := 0 to High(Frames.Image) do Result.Spectrogram.Db[CellPos] := Frames.Image[CellPos] + GainDb;
    StepDone;
  finally
    SetExceptionMask(SavedMask);
    SynthFFTRelease(Fft);
    Result.TotalSeconds := (GetTickCount64 - StartTick) / 1000;
  end;
end;

// ----- words ----------------------------------------------------------------------------------------

function TopicsOf(const Report: TSynthCheckReport; Level: TSynthCheckLevel; out Count: integer): string;
var
  FindingPos: integer;
begin
  Result := '';
  Count := 0;
  for FindingPos := 0 to High(Report.Findings) do
    if Report.Findings[FindingPos].Level = Level then
    begin
      if Count > 0 then Result := Result + ', ';
      Result := Result + Report.Findings[FindingPos].Topic;
      Inc(Count);
    end;
end;

function SynthCheckVerdict(const Report: TSynthCheckReport): string;
var
  Topics, Plural: string;
  Count: integer;
begin
  Topics := TopicsOf(Report, sclFix, Count);
  if Count > 0 then
  begin
    if Count > 1 then Plural := 's' else Plural := '';
    Exit(Format('needs work: %d thing%s to fix (%s)', [Count, Plural, Topics]));
  end;
  Topics := TopicsOf(Report, sclNote, Count);
  if Count > 0 then
  begin
    if Count > 1 then Plural := 's' else Plural := '';
    Exit(Format('fine under narration, %d note%s (%s)', [Count, Plural, Topics]));
  end;
  Result := 'fine under narration';
end;

function SynthCheckText(const Report: TSynthCheckReport): string;
const
  csMarks: array[TSynthCheckLevel] of string = ('ok  ', 'note', 'FIX ');
var
  Lines: TStringArray;
  FindingPos, FixPos, TopicWidth: integer;
  Extra, Shape: string;
  HasAdvice: boolean;
begin
  Lines := nil;
  if Report.Loop then Shape := 'a loop' else Shape := 'one pass';
  if Report.IsAudio then
    AddText(Lines, Format('%s: an audio file, %s s', [Report.Name, SynthFixedText(Report.Seconds, 1)]))
  else
    AddText(Lines, Format('%s: %s, %s BPM, %s, %d bars = %s s (%s)', [Report.Name, Report.Facts.KeyName,
      SynthShortText(Report.Facts.Tempo), Report.Facts.TimeText, Report.Facts.Bars, SynthFixedText(Report.Seconds, 1), Shape]));
  AddText(Lines, 'verdict: ' + SynthCheckVerdict(Report));
  AddText(Lines, '');
  TopicWidth := 0;
  for FindingPos := 0 to High(Report.Findings) do TopicWidth := Max(TopicWidth, Length(Report.Findings[FindingPos].Topic));
  for FindingPos := 0 to High(Report.Findings) do
    AddText(Lines, Format('  %s %s  %s', [csMarks[Report.Findings[FindingPos].Level],
      PadRight(Report.Findings[FindingPos].Topic, TopicWidth), Report.Findings[FindingPos].Text]));
  if Report.Sections <> nil then
  begin
    AddText(Lines, '');
    AddText(Lines, 'sections (LUFS; brightness = level above 2 kHz):');
    for FindingPos := 0 to High(Report.Sections) do
      with Report.Sections[FindingPos] do
      begin
        Extra := '';
        if HasLift then Extra := Extra + Format('  lift %s dB, %s dB brighter', [Signed(LiftDb, 1), Signed(LiftBrighterDb, 1)]);
        if HasBuild then Extra := Extra + Format('  build %s dB, %s dB brighter', [Signed(BuildDb, 1), Signed(BrighterDb, 1)]);
        AddText(Lines, Format('  %s bars %s-%s %s s  %s LUFS  brightness %s dB%s', [PadRight(Name, 10),
          PadLeft(IntToStr(FirstBar), 3), PadRight(IntToStr(FirstBar + Bars - 1), 3), PadLeft(SynthFixedText(Start, 1), 6),
          PadLeft(SynthFixedText(Lufs, 1), 6), PadLeft(SynthFixedText(BrightDb, 1), 6), Extra]));
      end;
  end;
  if Report.Tracks <> nil then
  begin
    AddText(Lines, '');
    AddText(Lines, 'tracks (share of the power: all / voice range / bass / highs; peak against the mix''s):');
    for FindingPos := 0 to High(Report.Tracks) do
      with Report.Tracks[FindingPos] do
        AddText(Lines, Format('  %s %s %s %% %s %% %s %% %s %%   %s dB', [PadRight(Name, 12), PadRight(InstrumentName, 12),
          PadLeft(SynthFixedText(100 * AllShare, 1), 5), PadLeft(SynthFixedText(100 * VoiceShare, 1), 5), PadLeft(SynthFixedText(100 * BassShare, 1), 5),
          PadLeft(SynthFixedText(100 * HighsShare, 1), 5), PadLeft(Signed(PeakDb, 1), 6)]));
  end;
  HasAdvice := False;
  for FindingPos := 0 to High(Report.Findings) do
    if (Report.Findings[FindingPos].Level <> sclOk) and (Report.Findings[FindingPos].Fixes <> nil) then
    begin
      if not HasAdvice then
      begin
        AddText(Lines, '');
        AddText(Lines, 'advice (change one thing, check again, compare):');
        HasAdvice := True;
      end;
      AddText(Lines, '  ' + Report.Findings[FindingPos].Topic + ':');
      for FixPos := 0 to High(Report.Findings[FindingPos].Fixes) do
        AddText(Lines, '    - ' + Report.Findings[FindingPos].Fixes[FixPos]);
    end;
  Result := Joined(Lines, LineEnding);
end;

end.
