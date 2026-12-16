(*
neuralsynthrender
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

// Playing a Synth score (render.py): every track's notes made by its instrument,
// the track's effects on its own sound, the tracks summed in score order, the
// master filter and the music loudness target (-28 LUFS integrated).
// A loop is rendered around its end (a tail past the end sounds at the start;
// filters are FFTs over the whole loop), so it repeats without a seam; a
// one-shot keeps its tails after the last bar, cut where they fall silent.
// A range of bars plays those bars as they sound in the whole piece, with the
// sounds of the 8 s before them, as a one-shot. The same score gives the same
// samples, whatever the thread count: each track is rendered on its own
// canvas with its own FFT plans and caches, and the canvases are summed in
// the score's track order.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthrender;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$modeswitch nestedprocvars}
{$ENDIF}
{$Q-}{$R-}
{$MINFPCONSTPREC 64}

interface

uses
  Classes, SysUtils, Math, syncobjs, neuralsynthdsp, neuralsynththeory, neuralsynthpatterns, neuralsynthadditive,
  neuralsynthinstruments, neuralsynthscore, neuralsynthevents, neuralsyntheffects;

const
  // Seconds a one-shot keeps after its last bar for the tails (cut where it falls silent).
  csSynthTailSeconds: Double = 8.0;
  // Room before a one-shot's start for the first chord's cross-fade (cut from the result).
  csSynthBeforeSeconds: Double = 1.6;
  // A range of bars also plays the sounds held in this many seconds before it.
  csSynthLeadSeconds: Double = 8.0;
  // A note shorter than this takes the dynamic at its start; a longer one follows its
  // level when the level moves by at least csSynthShapedDb inside it.
  csSynthShapedSeconds: Double = 0.25;
  csSynthShapedDb: Double = 1.0;
  // fp / sfz: seconds the loud start is held and seconds it falls to the level.
  csSynthBurstHold: Double = 0.07;
  csSynthBurstFall: Double = 0.18;
  // The power of the way from the softest to the loudest tone of a note whose level moves.
  csSynthToneCurve: Double = 1.5;
  // The glide of a slurred note when no setting gives one (seconds).
  csSynthDefaultGlide: Double = 0.06;

type
  { Bars FirstBar to EndBar of a score: 0-based, EndBar not included. }
  // Coded by Claude (AI).
  TSynthBarRange = record
    FirstBar, EndBar: integer;
  end;

  { Where a render is: track TrackPos (0-based) of TrackCount, or TrackPos = TrackCount
    while the piece is finished (master filter, loudness); Fraction of the whole, 0 to 1. }
  // Coded by Claude (AI).
  TSynthRenderProgress = record
    TrackPos, TrackCount: integer;
    TrackName: string;
    Fraction: Double;
    // True while SynthCheckScore measures the finished render (Fraction: of the measuring).
    IsChecking: boolean;
  end;

  { Called only on the thread that called SynthRenderScore, outside any lock, between tracks
    and inside them (at most every 100 ms); False cancels (ESynthRenderCancelled). }
  // Coded by Claude (AI).
  TSynthRenderProgressEvent = function(const Progress: TSynthRenderProgress): boolean of object;

  { Track TrackPos's canvas: the piece (or the bars) is Channels[FirstPos .. FirstPos + SampleCount),
    before the master filter and the level (render.py render_music_stems' on_stem). }
  // Coded by Claude (AI).
  TSynthTrackStemEvent = procedure(TrackPos: integer; const Channels: TSynthChannels; FirstPos, SampleCount: Int64) of object;

  { Track Name played alone (render.py TrackStem): Channels on the piece's canvas (the
    loop; or Before samples of room, the piece or the bars, the tail), before the master
    filter and the level; Offset: the piece sample of the first bar rendered (0 for the whole
    piece); Skipped: its notes left out. }
  // Coded by Claude (AI).
  TSynthTrackStem = record
    Name: string;
    Channels: TSynthChannels;
    Before, Offset: Int64;
    Skipped: TSynthSkippedNotes;
  end;

  { Track TrackPos's stem from elsewhere (made with the same score, layout and bars), on the
    calling thread: True with Stem; False when there is none (OnKeptStem) or to leave it out of a mix. }
  // Coded by Claude (AI).
  TSynthStemSourceEvent = function(TrackPos: integer; out Stem: TSynthTrackStem): boolean of object;
  // A track rendered now, on the calling thread in score order, before it is summed.
  // Coded by Claude (AI).
  TSynthStemRenderedEvent = procedure(TrackPos: integer; const Stem: TSynthTrackStem) of object;

  { HasBars: only Bars (SynthParseBarRange). ThreadCount: tracks rendered at once, each
    thread taking the next track; at most ThreadCount tracks past the last one summed are
    held (a program needs cthreads on Unix for more than 1). OnTrackRendered: each track's sound on
    the thread that rendered it (several at once: it must be thread-safe; a kept stem's on the
    calling thread); OnTrackStem: then on the calling thread, in score order, before the track is
    summed. OnKeptStem: asked for every track before any is rendered; a track it gives is mixed as
    given, not rendered (the fast re-render). OnStemRendered: every track rendered now. }
  // Coded by Claude (AI).
  TSynthRenderOptions = record
    HasBars: boolean;
    Bars: TSynthBarRange;
    ThreadCount: integer;
    OnProgress: TSynthRenderProgressEvent;
    OnTrackRendered, OnTrackStem: TSynthTrackStemEvent;
    OnKeptStem: TSynthStemSourceEvent;
    OnStemRendered: TSynthStemRenderedEvent;
  end;

  // The render was cancelled (OnProgress returned False).
  // Coded by Claude (AI).
  ESynthRenderCancelled = class(Exception);
  // A score the renderer refuses (over the limits, a range outside the score).
  // Coded by Claude (AI).
  ESynthRenderRefused = class(Exception);

  { A finished render: stereo Channels at 48 kHz (values rounded to Single); Warnings:
    sentences (notes left out, notes outside an instrument's range); Gain: the linear
    gain that set the loudness; Loudness: the LUFS integrated after the gain (measured
    before it plus the gain; NegInfinity when gated out, gain 1); Peak: linear, of Channels;
    FirstSample: the piece sample of Channels' first sample. }
  // Coded by Claude (AI).
  TSynthRender = record
    Channels: TSynthChannels;
    Warnings: TStringArray;
    Facts: TSynthScoreFacts;
    Gain, Loudness, Peak: Double;
    FirstSample: Int64;
  end;

  { How a whole piece's mix was finished (render.py MixFacts): Gain set it to csSynthMusicLufs;
    SampleCount: its length (a one-shot cut where its tails fall silent). }
  // Coded by Claude (AI).
  TSynthMixFacts = record
    Gain: Double;
    SampleCount: Int64;
  end;

function SynthDefaultRenderOptions: TSynthRenderOptions;
// Track TrackPos of Score alone as SynthRenderScore plays it (Options: Bars and OnProgress).
function SynthRenderTrackStem(const Score: TSynthScore; TrackPos: integer; const Options: TSynthRenderOptions): TSynthTrackStem;
{ The score as audio, finished to csSynthMusicLufs. Raises ESynthRenderRefused, ESynthRenderCancelled
  or a track's own exception (the same class on any thread count); nothing is kept then. }
function SynthRenderScore(const Score: TSynthScore; const Options: TSynthRenderOptions): TSynthRender;
{ The stems Source gives (one at a time, in score order; False leaves a track out) summed, through
  the master filter, set to Whole.Gain and cut at Whole.SampleCount: a listening mix (mix_track_stems). }
function SynthMixTrackStems(const Score: TSynthScore; const Options: TSynthRenderOptions;
  Source: TSynthStemSourceEvent; const Whole: TSynthMixFacts): TSynthRender;
// '' when the renderer plays Score, else the sentence that refuses it (the 512 bars, the 600 s).
function SynthRenderLimitProblem(const Score: TSynthScore): string;
// One sentence per track and instrument whose notes leave the instrument's written range.
function SynthRangeWarnings(const Score: TSynthScore): TStringArray;
// SynthRenderScore's Warnings without the audio (the notes voiced, nothing made).
function SynthScoreWarnings(const Score: TSynthScore): TStringArray;
// The sentences of the notes left out (outside 20 Hz to 12 kHz), per track and section.
function SynthSkippedWarnings(const Score: TSynthScore; const Skipped: TSynthSkippedNotes): TStringArray;
{ '33-48' (both included, 1-based), '33' or a section's name, checked against Score;
  raises ESynthRenderRefused with a sentence. }
function SynthParseBarRange(const Text: string; const Score: TSynthScore): TSynthBarRange;
{ The 16-bit WAV of Render, written as FileName.part and renamed: never half a file. When the
  rename fails the .part file is kept and the exception's sentence names it. }
procedure SynthWriteRenderWav(const FileName: string; const Render: TSynthRender);

implementation

type
  { The layout of a canvas in piece samples (render.py _Canvas): circular over the
    loop (Wrap), else linear with Before samples of room and the tail after Length. }
  // Coded by Claude (AI).
  TCanvasLayout = record
    Wrap, Windowed: boolean;
    Offset, Length, Before, Lead, Size, PieceSamples: Int64;
  end;

  // Coded by Claude (AI).
  TMakeSound = function(const Played: TSynthSettingValues): TSynthChannels is nested;

  { A track's sounds by their inputs (drum hits, plain notes, pad waves); the cached
    arrays are shared, never scaled in place. Emptied when it holds more than Limit samples. }
  // Coded by Claude (AI).
  TTrackSoundCache = class
  private
    FKeys: TStringList;
    FSounds: array of TSynthChannels;
    FPads: array of TSynthPadLayers;
    FHeldSamples, FLimit: Int64;
    procedure Store(const Key: string; const Sound: TSynthChannels; const Pad: TSynthPadLayers; SampleCount: Int64);
  public
    constructor Create(Limit: Int64);
    destructor Destroy; override;
    function FindSound(const Key: string; out Sound: TSynthChannels): boolean;
    procedure AddSound(const Key: string; const Sound: TSynthChannels);
    function FindPad(const Key: string; out Pad: TSynthPadLayers): boolean;
    procedure AddPad(const Key: string; const Pad: TSynthPadLayers);
  end;

  TRenderJob = class;

  { The canvases of one track: one per (echo, reverb) setting its sections use (one
    for a track without effects), in the order the sections first use them. }
  // Coded by Claude (AI).
  TTrackCanvases = record
    Echoes: array of TSynthEcho;
    Reverbs: array of TSynthReverb;
    Groups: array of TSynthChannels;
    UsesBus: boolean;
  end;

  { What a track's render needs: the job (read only), its FFT plans and cache. Dry: the
    notes voiced (Skipped filled), no sound made. }
  // Coded by Claude (AI).
  TTrackRender = record
    Job: TRenderJob;
    TrackPos: integer;
    Dry: boolean;
    Fft: TSynthFFT;
    Cache: TTrackSoundCache;
    Skipped: TSynthSkippedNotes;
    Canvases: TTrackCanvases;
  end;

  { One render: the score, the layout and the progress shared by the tracks (under Lock). }
  // Coded by Claude (AI).
  TRenderJob = class
  public
    Score: TSynthScore;
    Layout: TCanvasLayout;
    Options: TSynthRenderOptions;
    Lock: TCriticalSection;
    Cancelled: boolean;
    CallerThread: TThreadID;
    TrackFractions: array of Double;
    LastTrackPos: integer;
    LastReport: QWord;
    { The track queue of several threads: the next track to take; the tracks summed; a
      thread takes a track only below SummedCount + Window. Sounds and Skips: the finished
      tracks not summed yet (Finished set). Failure: the first exception a thread raised. }
    NextTrack, SummedCount, Window: integer;
    Sounds: array of TSynthChannels;
    Skips: array of TSynthSkippedNotes;
    Finished: array of boolean;
    // The tracks OnKeptStem gave (their Sounds and Skips set, Finished before any thread starts).
    Kept: array of boolean;
    Failure: TObject;
    constructor Create(const AScore: TSynthScore; const AOptions: TSynthRenderOptions);
    destructor Destroy; override;
    // Records track TrackPos at Fraction (of the track); on the caller's thread also Publish.
    // Raises ESynthRenderCancelled once the render is cancelled.
    procedure Report(TrackPos: integer; Fraction: Double; Force: boolean = False);
    // Calls OnProgress (caller's thread only, at most every 100 ms unless Force); False cancels.
    procedure Publish(Force: boolean);
  end;

  // Takes the job's next track until none is left, the render fails or it is cancelled.
  // Coded by Claude (AI).
  TTrackThread = class(TThread)
  public
    Job: TRenderJob;
    procedure Execute; override;
  end;

// ----- small helpers ---------------------------------------------------------------------------

function DbGain(Db: Double): Double;
begin
  Result := Power(10.0, Db / 20);
end;

function StereoZeros(SampleCount: Int64): TSynthChannels;
begin
  Result := nil;
  SetLength(Result, 2);
  SetLength(Result[0], SampleCount);
  SetLength(Result[1], SampleCount);
end;

// Target += Source, channel by channel (equal lengths).
procedure AddChannels(var Target: TSynthChannels; const Source: TSynthChannels);
var
  ChannelPos, SamplePos: integer;
begin
  for ChannelPos := 0 to High(Source) do
    for SamplePos := 0 to High(Source[ChannelPos]) do
      Target[ChannelPos][SamplePos] := Target[ChannelPos][SamplePos] + Source[ChannelPos][SamplePos];
end;

type
  // Coded by Claude (AI).
  TPartTest = function(const Part: TSynthTrackPart): boolean is nested;

// Whether any part of Track passes Test.
function AnyPart(const Track: TSynthTrack; Test: TPartTest): boolean;
var
  PartPos: integer;
begin
  for PartPos := 0 to High(Track.Parts) do
    if Test(Track.Parts[PartPos]) then Exit(True);
  Result := False;
end;

function DoubleKey(Value: Double): string;
begin
  Result := IntToHex(PInt64(@Value)^, 16);
end;

function SettingsKey(const Settings: TSynthSettingValues): string;
var
  SettingPos: integer;
begin
  Result := '';
  for SettingPos := 0 to High(Settings) do Result := Result + DoubleKey(Settings[SettingPos]) + ',';
end;

// Python's str() of a tuple of ints: (57, 60, 64) and (57,).
function PythonTuple(const Values: TSynthIntegerArray): string;
var
  ValuePos: integer;
begin
  Result := '(';
  for ValuePos := 0 to High(Values) do
  begin
    if ValuePos > 0 then Result := Result + ', ';
    Result := Result + IntToStr(Values[ValuePos]);
  end;
  if Length(Values) = 1 then Result := Result + ',';
  Result := Result + ')';
end;

function SettingOr(Instrument: TSynthInstrument; const Settings: TSynthSettingValues; const SettingName: string;
  Missing: Double): Double;
var
  SettingPos: integer;
begin
  SettingPos := Instrument.SettingIndex(SettingName);
  if SettingPos < 0 then Result := Missing else Result := Settings[SettingPos];
end;

function SameEcho(const A, B: TSynthEcho): boolean;
begin
  if A.IsOn <> B.IsOn then Exit(False);
  Result := (not A.IsOn) or ((A.Delay = B.Delay) and (A.Feedback = B.Feedback) and (A.Repeats = B.Repeats) and
    (A.PingPong = B.PingPong));
end;

function SameReverb(const A, B: TSynthReverb): boolean;
begin
  if A.IsOn <> B.IsOn then Exit(False);
  Result := (not A.IsOn) or ((A.Size = B.Size) and (A.Mix = B.Mix) and (A.Tone = B.Tone) and (A.Predelay = B.Predelay));
end;

function PartUsesBus(const Part: TSynthTrackPart): boolean;
begin
  Result := (Length(Part.VolumeCurve.Points) > 0) or (Length(Part.Width.Points) > 0) or
    (Length(Part.Lowpass.Points) > 0) or (Length(Part.Highpass.Points) > 0) or Part.Duck.IsOn or Part.Gate.IsOn or
    Part.Echo.IsOn or Part.Reverb.IsOn;
end;

function TrackUsesBus(const Track: TSynthTrack): boolean;
begin
  Result := AnyPart(Track, @PartUsesBus);
end;

function SectionStart(const Score: TSynthScore; SectionIndex: integer): Int64;
begin
  Result := Score.Sections[SectionIndex].FirstBar * Score.Bar;
end;

function SectionSamples(const Score: TSynthScore; SectionIndex: integer): Int64;
begin
  Result := Score.Sections[SectionIndex].Bars * Score.Bar;
end;

// ----- the sound cache ---------------------------------------------------------------------------

constructor TTrackSoundCache.Create(Limit: Int64);
begin
  inherited Create;
  FKeys := TStringList.Create;
  FKeys.CaseSensitive := True;
  FKeys.Sorted := True;
  FKeys.Duplicates := dupIgnore;
  FLimit := Limit;
end;

destructor TTrackSoundCache.Destroy;
begin
  FKeys.Free;
  inherited Destroy;
end;

procedure TTrackSoundCache.Store(const Key: string; const Sound: TSynthChannels; const Pad: TSynthPadLayers;
  SampleCount: Int64);
var
  EntryPos: integer;
begin
  if FHeldSamples + SampleCount > FLimit then
  begin
    FKeys.Clear;
    FSounds := nil;
    FPads := nil;
    FHeldSamples := 0;
  end;
  EntryPos := Length(FSounds);
  SetLength(FSounds, EntryPos + 1);
  SetLength(FPads, EntryPos + 1);
  FSounds[EntryPos] := Sound;
  FPads[EntryPos] := Pad;
  FKeys.AddObject(Key, TObject(PtrInt(EntryPos)));
  Inc(FHeldSamples, SampleCount);
end;

function TTrackSoundCache.FindSound(const Key: string; out Sound: TSynthChannels): boolean;
var
  KeyPos: integer;
begin
  Result := FKeys.Find(Key, KeyPos);
  if Result then Sound := FSounds[PtrInt(FKeys.Objects[KeyPos])] else Sound := nil;
end;

procedure TTrackSoundCache.AddSound(const Key: string; const Sound: TSynthChannels);
var
  SampleCount: Int64;
  ChannelPos: integer;
begin
  SampleCount := 0;
  for ChannelPos := 0 to High(Sound) do Inc(SampleCount, Length(Sound[ChannelPos]));
  Store(Key, Sound, Default(TSynthPadLayers), SampleCount);
end;

function TTrackSoundCache.FindPad(const Key: string; out Pad: TSynthPadLayers): boolean;
var
  KeyPos: integer;
begin
  Result := FKeys.Find(Key, KeyPos);
  if Result then Pad := FPads[PtrInt(FKeys.Objects[KeyPos])] else Pad := Default(TSynthPadLayers);
end;

procedure TTrackSoundCache.AddPad(const Key: string; const Pad: TSynthPadLayers);
begin
  Store(Key, nil, Pad, 4 * Int64(csSynthPadTable));
end;

// ----- the canvas --------------------------------------------------------------------------------

function MakeLayout(const Score: TSynthScore; HasBars: boolean; const Bars: TSynthBarRange): TCanvasLayout;
begin
  Result := Default(TCanvasLayout);
  Result.PieceSamples := SynthScoreSamples(Score);
  Result.Wrap := Score.Loop and not HasBars;
  Result.Windowed := HasBars;
  if HasBars then
  begin
    Result.Offset := Bars.FirstBar * Score.Bar;
    Result.Length := (Bars.EndBar - Bars.FirstBar) * Score.Bar;
  end
  else
    Result.Length := Result.PieceSamples;
  if Result.Wrap then
    Result.Before := 0
  else if HasBars then
    Result.Before := SynthSampleCount(csSynthLeadSeconds)
  else
    Result.Before := SynthSampleCount(csSynthBeforeSeconds);
  if Result.Windowed then Result.Lead := Result.Before else Result.Lead := 0;
  if Result.Wrap then
    Result.Size := Result.Length
  else
    Result.Size := Result.Before + Result.Length + SynthSampleCount(csSynthTailSeconds);
end;

// Whether a sound held Held samples from piece sample Start belongs on the canvas.
function Reaches(const Layout: TCanvasLayout; Start, Held: Int64): boolean;
begin
  if not Layout.Windowed then Exit(True);
  Result := (Start < Layout.Offset + Layout.Length) and (Start + Held > Layout.Offset - Layout.Before);
end;

{ Adds Sound (mono or stereo) at piece sample Start: each sample times Gain, then times
  the side's pan gain (1 - Pan left, 1 + Pan right); around the loop or clipped. }
procedure AddSound(const Layout: TCanvasLayout; var Canvas: TSynthChannels; Start: Int64; const Sound: TSynthChannels;
  Gain, Pan: Double);
var
  ChannelPos, SourcePos, SamplePos, FirstPos, LastPos: integer;
  At: Int64;
  Side: Double;
begin
  for ChannelPos := 0 to 1 do
  begin
    if ChannelPos = 0 then Side := 1 - Pan else Side := 1 + Pan;
    if Length(Sound) > 1 then SourcePos := ChannelPos else SourcePos := 0;
    if Layout.Wrap then
    begin
      SynthCircularAdd(Canvas[ChannelPos], Start, Sound[SourcePos], Gain, Side);
      Continue;
    end;
    At := Start - Layout.Offset + Layout.Before;
    FirstPos := integer(Max(Int64(0), -At));
    LastPos := integer(Min(Int64(High(Sound[SourcePos])), Layout.Size - 1 - At));
    for SamplePos := FirstPos to LastPos do
      Canvas[ChannelPos][At + SamplePos] := Canvas[ChannelPos][At + SamplePos] + Sound[SourcePos][SamplePos] * Gain * Side;
  end;
end;

// A per-sample curve over the piece laid over the canvas: its first value before the start, its last after the end.
function Stretched(const Layout: TCanvasLayout; const Piece: TSynthSignal): TSynthSignal;
var
  SamplePos: integer;
  At: Int64;
begin
  if Layout.Wrap then Exit(Piece);
  SetLength(Result, Layout.Size);
  for SamplePos := 0 to Layout.Size - 1 do
  begin
    At := EnsureRange(SamplePos + Layout.Offset - Layout.Before, 0, Int64(High(Piece)));
    Result[SamplePos] := Piece[At];
  end;
end;

// ----- dynamics ----------------------------------------------------------------------------------

function EventPlain(const Event: TSynthStepEvent): boolean;
var
  LevelPos: integer;
begin
  if (Length(Event.Slurred) > 0) or (Length(Event.Step.Changes) > 0) or (Event.Step.Burst <> 0) then Exit(False);
  for LevelPos := 0 to High(Event.Levels) do
    if (Event.Levels[LevelPos].Level <> 0) or (Event.Levels[LevelPos].LevelEnd <> 0) then Exit(False);
  Result := True;
end;

{ An event's dynamic over SampleCount samples (render.py _dynamic): StartDb, the dB at
  its start; Curve, the dB per sample when the level moves inside it, else nil. }
procedure EventDynamic(const Event: TSynthStepEvent; SampleCount: integer; out StartDb: Double; out Curve: TSynthSignal);
var
  LevelPos, SamplePos: integer;
  At, Db: TSynthSignal;
  Fall: Double;
begin
  Curve := nil;
  StartDb := Event.Levels[0].Level + Event.Step.Burst;
  if Event.Length < csSynthShapedSeconds * csSynthRate then Exit;
  SetLength(At, 2 * Length(Event.Levels));
  SetLength(Db, 2 * Length(Event.Levels));
  for LevelPos := 0 to High(Event.Levels) do
  begin
    At[2 * LevelPos] := Event.Levels[LevelPos].Offset;
    if LevelPos < High(Event.Levels) then
      At[2 * LevelPos + 1] := Event.Levels[LevelPos + 1].Offset - 1
    else
      At[2 * LevelPos + 1] := Event.Length - 1;
    Db[2 * LevelPos] := Event.Levels[LevelPos].Level;
    Db[2 * LevelPos + 1] := Event.Levels[LevelPos].LevelEnd;
  end;
  if (MaxValue(Db) - MinValue(Db) < csSynthShapedDb) and (Event.Step.Burst = 0) then Exit;
  SetLength(Curve, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Curve[SamplePos] := SynthInterp(SamplePos, At, Db);
    if Event.Step.Burst <> 0 then
    begin
      Fall := EnsureRange((SamplePos - csSynthBurstHold * csSynthRate) / (csSynthBurstFall * csSynthRate), 0.0, 1.0);
      Curve[SamplePos] := Curve[SamplePos] + Event.Step.Burst * (0.5 + 0.5 * Cos(csSynthPi * Fall));
    end;
  end;
end;

// Settings as Instrument plays Db louder than an unmarked note (whole dB).
function Toned(Instrument: TSynthInstrument; const Settings: TSynthSettingValues; Db: Double): TSynthSettingValues;
var
  Whole: Double;
begin
  Whole := Round(Db);
  if Assigned(Instrument.Respond) and (Whole <> 0) then
  begin
    Result := Copy(Settings);
    Instrument.Respond(Instrument, Result, Whole);
  end
  else
    Result := Settings;
end;

// Curve over Size samples: cut, or held at its last value.
function CurveAt(const Curve: TSynthSignal; SamplePos: integer): Double;
begin
  if SamplePos < Length(Curve) then Result := Curve[SamplePos] else Result := Curve[High(Curve)];
end;

{ An event's sound with its dynamics (render.py _expressive): Make(settings) is the note
  or hit; SampleCount: the samples its level curve is laid over. A new array. }
function Expressive(Instrument: TSynthInstrument; const Settings: TSynthSettingValues; const Event: TSynthStepEvent;
  SampleCount: integer; Make: TMakeSound): TSynthChannels;
var
  StartDb, Accent, LowDb, HighDb, Share, Mixed: Double;
  Curve: TSynthSignal;
  Soft, Loud: TSynthChannels;
  Size, ChannelPos, SamplePos: integer;
  Blends: boolean;

  function At(const Sound: TSynthChannels; ChannelIndex, SampleIndex: integer): Double;
  begin
    if SampleIndex < Length(Sound[ChannelIndex]) then Result := Sound[ChannelIndex][SampleIndex] else Result := 0;
  end;

begin
  EventDynamic(Event, SampleCount, StartDb, Curve);
  Accent := SettingOr(Instrument, Settings, 'touch', 0.0) * 20 * Log10(Event.Gain);
  Result := nil;
  if Curve = nil then
  begin
    Soft := Make(Toned(Instrument, Settings, StartDb + Accent));
    SetLength(Result, Length(Soft));
    for ChannelPos := 0 to High(Soft) do
    begin
      SetLength(Result[ChannelPos], Length(Soft[ChannelPos]));
      for SamplePos := 0 to High(Soft[ChannelPos]) do
        Result[ChannelPos][SamplePos] := Soft[ChannelPos][SamplePos] * DbGain(StartDb);
    end;
    Exit;
  end;
  LowDb := MinValue(Curve) + Accent;
  HighDb := MaxValue(Curve) + Accent;
  Soft := Make(Toned(Instrument, Settings, LowDb));
  Size := Length(Soft[0]);
  Blends := Assigned(Instrument.Respond) and (Round(LowDb) <> Round(HighDb));
  Loud := nil;
  if Blends then
  begin
    Loud := Make(Toned(Instrument, Settings, HighDb));
    Size := Max(Size, Length(Loud[0]));
  end;
  SetLength(Result, Length(Soft));
  for ChannelPos := 0 to High(Soft) do
  begin
    SetLength(Result[ChannelPos], Size);
    for SamplePos := 0 to Size - 1 do
    begin
      Mixed := At(Soft, ChannelPos, SamplePos);
      if Blends then
      begin
        Share := Power(EnsureRange((CurveAt(Curve, SamplePos) + Accent - LowDb) / (HighDb - LowDb), 0.0, 1.0),
          csSynthToneCurve);
        Mixed := Mixed + (At(Loud, ChannelPos, SamplePos) - Mixed) * Share;
      end;
      Result[ChannelPos][SamplePos] := Mixed * Power(10.0, CurveAt(Curve, SamplePos) / 20);
    end;
  end;
end;

// ----- progress ----------------------------------------------------------------------------------

constructor TRenderJob.Create(const AScore: TSynthScore; const AOptions: TSynthRenderOptions);
begin
  inherited Create;
  Score := AScore;
  Options := AOptions;
  Lock := TCriticalSection.Create;
  CallerThread := GetCurrentThreadId;
  // One more entry: the finishing of the piece (master filter, loudness).
  SetLength(TrackFractions, Length(Score.Tracks) + 1);
end;

destructor TRenderJob.Destroy;
begin
  Failure.Free;
  Lock.Free;
  inherited Destroy;
end;

procedure TRenderJob.Report(TrackPos: integer; Fraction: Double; Force: boolean);
begin
  if Cancelled then raise ESynthRenderCancelled.Create('The render was cancelled.');
  Lock.Acquire;
  try
    TrackFractions[TrackPos] := Fraction;
    LastTrackPos := TrackPos;
  finally
    Lock.Release;
  end;
  if GetCurrentThreadId = CallerThread then Publish(Force);
end;

procedure TRenderJob.Publish(Force: boolean);
var
  Progress: TSynthRenderProgress;
  Done: Double;
  TrackPos: integer;
  Ticks: QWord;
begin
  if Assigned(Options.OnProgress) then
  begin
    Ticks := GetTickCount64;
    if (not Force) and (Ticks - LastReport < 100) then Exit;
    LastReport := Ticks;
    Lock.Acquire;
    try
      Done := 0;
      for TrackPos := 0 to High(TrackFractions) do Done := Done + TrackFractions[TrackPos];
      Progress.TrackPos := LastTrackPos;
    finally
      Lock.Release;
    end;
    Progress.TrackCount := Length(Score.Tracks);
    Progress.IsChecking := False;
    if Progress.TrackPos < Length(Score.Tracks) then Progress.TrackName := Score.Tracks[Progress.TrackPos].Name
    else Progress.TrackName := '';
    Progress.Fraction := Done / Length(TrackFractions);
    if not Options.OnProgress(Progress) then
    begin
      Lock.Acquire;
      Cancelled := True;
      Lock.Release;
    end;
  end;
  if Cancelled then raise ESynthRenderCancelled.Create('The render was cancelled.');
end;

// ----- a track's notes ---------------------------------------------------------------------------

// The position in Canvases of the canvas for Part's (echo, reverb), made when missing.
function CanvasFor(var Render: TTrackRender; const Part: TSynthTrackPart): integer;
var
  GroupPos: integer;
begin
  with Render.Canvases do
  begin
    if not UsesBus then
      GroupPos := 0
    else
    begin
      GroupPos := 0;
      while (GroupPos < Length(Groups)) and not (SameEcho(Echoes[GroupPos], Part.Echo) and
        SameReverb(Reverbs[GroupPos], Part.Reverb)) do Inc(GroupPos);
    end;
    if GroupPos = Length(Groups) then
    begin
      SetLength(Groups, GroupPos + 1);
      SetLength(Echoes, GroupPos + 1);
      SetLength(Reverbs, GroupPos + 1);
      Groups[GroupPos] := StereoZeros(Render.Job.Layout.Size);
      Echoes[GroupPos] := Part.Echo;
      Reverbs[GroupPos] := Part.Reverb;
    end;
  end;
  Result := GroupPos;
end;

// A pad's waves of Notes with Settings and its seed (cached per track).
function PadWaves(var Render: TTrackRender; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  const Notes: TSynthIntegerArray; SubNote: integer; const SeedText: string): TSynthPadLayers;
var
  Key: string;
begin
  Key := 'pad|' + Instrument.Name + '|' + SeedText + '|' + IntToStr(SubNote) + '|' + PythonTuple(Notes) + '|' +
    SettingsKey(Settings);
  if Render.Cache.FindPad(Key, Result) then Exit;
  Result := Instrument.PadLayers(Render.Fft, Settings, Notes, SubNote, SeedText);
  SynthFFTRelease(Render.Fft);
  Render.Cache.AddPad(Key, Result);
end;

{ Adds SampleCount samples of a pad's waves from piece sample First: each times Envelope,
  Level and the side's pan gain; the airy layer swells every 'swell' bars of the piece. }
procedure AddPadSound(var Render: TTrackRender; var Canvas: TSynthChannels; const Settings: TSynthSettingValues;
  Instrument: TSynthInstrument; const Waves: TSynthPadLayers; First: Int64; const Envelope: TSynthSignal;
  Level, Pan: Double);
var
  Sound: TSynthChannels;
  SampleCount, SamplePos, ChannelPos: integer;
  At, TablePos: Int64;
  Swell, Value: Double;
begin
  SampleCount := Length(Envelope);
  Sound := StereoZeros(SampleCount);
  Swell := SettingOr(Instrument, Settings, 'swell', 0.0);
  for SamplePos := 0 to SampleCount - 1 do
  begin
    At := First + SamplePos;
    TablePos := ((At mod csSynthPadTable) + csSynthPadTable) mod csSynthPadTable;
    for ChannelPos := 0 to 1 do
    begin
      Value := Waves.Wave[ChannelPos][TablePos];
      if Waves.Airy <> nil then
        Value := Value + Waves.Airy[ChannelPos][TablePos] *
          (0.5 - 0.5 * Cos(2 * csSynthPi * At / (Swell * Render.Job.Score.Bar)));
      if ChannelPos = 0 then
        Sound[ChannelPos][SamplePos] := Value * Envelope[SamplePos] * Level * (1 - Pan)
      else
        Sound[ChannelPos][SamplePos] := Value * Envelope[SamplePos] * Level * (1 + Pan);
    end;
  end;
  AddSound(Render.Job.Layout, Canvas, First, Sound, 1.0, 0.0);
end;

// A held pad note or chord: an attack fade-in and a release fade-out after its held steps.
procedure AddPadNote(var Render: TTrackRender; var Canvas: TSynthChannels; const Track: TSynthTrack;
  const Part: TSynthTrackPart; const Pitches: TSynthIntegerArray; SubNote: integer; const Event: TSynthStepEvent;
  Level: Double);
var
  Instrument: TSynthInstrument;
  AttackCount, ReleaseCount, SampleCount, SamplePos: integer;
  Envelope: TSynthSignal;
  Closing: Double;
  Waves: TSynthPadLayers;
begin
  Instrument := SynthPartInstrument(Track, Part);
  AttackCount := Max(SynthSampleCount(Instrument.SettingValue(Part.Settings, 'attack')), 1);
  ReleaseCount := Max(SynthSampleCount(Instrument.SettingValue(Part.Settings, 'release')), 1);
  SampleCount := Event.Length + ReleaseCount;
  SetLength(Envelope, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do
  begin
    if SamplePos < Event.Length then
      Closing := 1.0
    else
      Closing := Cos(0.5 * csSynthPi * EnsureRange((SamplePos - Event.Length) / ReleaseCount, 0.0, 1.0));
    Envelope[SamplePos] := EnsureRange((SamplePos + 0.5) / AttackCount, 0.0, 1.0) * Closing;
  end;
  Waves := PadWaves(Render, Instrument, Part.Settings, Pitches, SubNote,
    Format('studio:%d:%s:%s', [Render.Job.Score.Seed, Track.Name, PythonTuple(Pitches)]));
  AddPadSound(Render, Canvas, Part.Settings, Instrument, Waves, Event.Start, Envelope, Level * Event.Gain, Part.Pan);
end;

// The slurred notes of Event for its instrument (render.py _phrase); follows the voicer.
function EventPhrase(var Voicer: TSynthVoicer; const Score: TSynthScore; SectionIndex: integer;
  const Part: TSynthTrackPart; const Event: TSynthStepEvent; FirstPitch: integer; const Settings: TSynthSettingValues;
  Instrument: TSynthInstrument): TSynthPhrase;
var
  SlurredPos, ChangePos, MarkPos, ChoicePos, SettingPos: integer;
  Step: TSynthStep;
  Glide: Double;
  Pitches: TSynthIntegerArray;
  Played: TSynthSettingValues;
  Words: TStringList;
  MarkName: string;
begin
  Result := nil;
  SetLength(Result, Length(Event.Slurred));
  for SlurredPos := 0 to High(Event.Slurred) do
  begin
    Step := Event.Slurred[SlurredPos].Step;
    Glide := SettingOr(Instrument, Settings, 'glide', csSynthDefaultGlide);
    for ChangePos := 0 to High(Step.Changes) do
      if Step.Changes[ChangePos].Name = 'glide' then Glide := Step.Changes[ChangePos].Value;
    Pitches := SynthVoicerPitches(Voicer, Score, SectionIndex,
      SynthChordPosAt(Score.Sections[SectionIndex], Event.Start + Event.Slurred[SlurredPos].Offset), Step, Part);
    Result[SlurredPos] := Default(TSynthPhraseNote);
    Result[SlurredPos].StartSample := Event.Slurred[SlurredPos].Offset;
    Result[SlurredPos].Semitones := Pitches[0] - FirstPitch;
    Result[SlurredPos].GlideSamples := SynthSampleCount(Glide);
    // A choir note whose mark names its syllable or vowel sings its own (render.py _sung).
    if (Instrument.SettingIndex('syllable') < 0) or (Instrument.SettingIndex('vowel') < 0) then Continue;
    Words := TStringList.Create;
    try
      Words.Add('syllable');
      Words.Add('vowel');
      Words.Add('default');
      for SettingPos := 0 to High(Instrument.Settings) do
        if (Instrument.Settings[SettingPos].Name = 'syllable') or (Instrument.Settings[SettingPos].Name = 'vowel') then
          for ChoicePos := 0 to High(Instrument.Settings[SettingPos].Choices) do
            Words.Add(Instrument.Settings[SettingPos].Choices[ChoicePos]);
      for MarkPos := 0 to High(Step.Marks) do
      begin
        MarkName := Step.Marks[MarkPos];
        if Pos('=', MarkName) > 0 then MarkName := Copy(MarkName, 1, Pos('=', MarkName) - 1);
        if Words.IndexOf(MarkName) >= 0 then
        begin
          Played := SynthSettingsWithChanges(Instrument, Part.Settings, Step.Changes);
          Result[SlurredPos].Sung := True;
          Result[SlurredPos].Syllable := Round(Instrument.SettingValue(Played, 'syllable'));
          Result[SlurredPos].Vowel := Round(Instrument.SettingValue(Played, 'vowel'));
          Break;
        end;
      end;
    finally
      Words.Free;
    end;
  end;
end;

// A drum or note track's events, each made alone and added at its time (render.py _render_hits).
procedure RenderHits(var Render: TTrackRender; const Track: TSynthTrack);
var
  Score: TSynthScore;
  StepEvents: TSynthTrackStepEvents;
  Voicer: TSynthVoicer;
  RangePos, EventPos, SectionIndex, GroupPos, PitchPos, ChordPos, SampleCount, EventTotal, EventsDone: integer;
  Part: TSynthTrackPart;
  Instrument: TSynthInstrument;
  Event: TSynthStepEvent;
  Level, Pan, Scale, PadLevel, StartDb: Double;
  Plain, Heard: boolean;
  Settings: TSynthSettingValues;
  Pitches: TSynthIntegerArray;
  Phrase: TSynthPhrase;
  SeedText: string;
  Sound: TSynthChannels;
  Pitch: integer;
  Unused: TSynthSignal;

  function Hit(const Played: TSynthSettingValues): TSynthChannels;
  var
    Key: string;
  begin
    Key := 'hit|' + Instrument.Name + '|' + IntToStr(Event.Length) + '|' + SettingsKey(Played);
    if Render.Cache.FindSound(Key, Result) then Exit;
    Result := Instrument.Hit(Render.Fft, Played, Event.Length / csSynthRate);
    Render.Cache.AddSound(Key, Result);
  end;

  function Note(const Played: TSynthSettingValues): TSynthChannels;
  var
    Key: string;
  begin
    if Phrase <> nil then
    begin
      Result := Instrument.Note(Render.Fft, SynthNoteHz(Pitch), SampleCount, Played, SeedText, Phrase);
      Exit;
    end;
    Key := 'note|' + Instrument.Name + '|' + IntToStr(Pitch) + '|' + IntToStr(SampleCount) + '|' + SeedText + '|' +
      SettingsKey(Played);
    if Render.Cache.FindSound(Key, Result) then Exit;
    Result := Instrument.Note(Render.Fft, SynthNoteHz(Pitch), SampleCount, Played, SeedText);
    Render.Cache.AddSound(Key, Result);
  end;

begin
  Score := Render.Job.Score;
  StepEvents := SynthTrackStepEvents(Score, Track);
  SynthVoicerInit(Voicer);
  EventTotal := Max(Length(StepEvents.Events), 1);
  EventsDone := 0;
  for RangePos := 0 to High(StepEvents.SectionIndexes) do
  begin
    SectionIndex := StepEvents.SectionIndexes[RangePos];
    Part := Track.Parts[StepEvents.PartPositions[RangePos]];
    Instrument := SynthPartInstrument(Track, Part);
    if not Render.Dry then GroupPos := CanvasFor(Render, Part);
    Level := Instrument.Level * DbGain(Part.VolumeDb);
    for EventPos := StepEvents.FirstEvents[RangePos] to StepEvents.FirstEvents[RangePos] +
      StepEvents.EventCounts[RangePos] - 1 do
    begin
      Inc(EventsDone);
      Render.Job.Report(Render.TrackPos, 0.9 * EventsDone / EventTotal);
      Event := StepEvents.Events[EventPos];
      if Odd(Event.StepIndex) then Pan := Part.Pan + Part.Spread else Pan := Part.Pan - Part.Spread;
      Pan := EnsureRange(Pan, -1.0, 1.0);
      Plain := EventPlain(Event) and not ((SettingOr(Instrument, Part.Settings, 'touch', 0.0) <> 0) and (Event.Gain <> 1.0));
      if Length(Event.Step.Changes) = 0 then
        Settings := Part.Settings
      else
        Settings := SynthSettingsWithChanges(Instrument, Part.Settings, Event.Step.Changes);
      Heard := Reaches(Render.Job.Layout, Event.Start, Event.Length);
      Phrase := nil;
      if Instrument.Kind = sikDrum then
      begin
        if Render.Dry or not Heard then Continue;
        if Plain then Sound := Hit(Settings) else Sound := Expressive(Instrument, Settings, Event, Event.Length, @Hit);
        AddSound(Render.Job.Layout, Render.Canvases.Groups[GroupPos], Event.Start, Sound, Level * Event.Gain, Pan);
        Continue;
      end;
      ChordPos := SynthChordPosAt(Score.Sections[SectionIndex], Event.Start);
      Pitches := SynthAudible(Render.Skipped, Track.Name, SectionIndex,
        SynthVoicerPitches(Voicer, Score, SectionIndex, ChordPos, Event.Step, Part));
      if Length(Pitches) = 0 then Continue;
      if Instrument.Kind = sikPad then
      begin
        if Heard and not Render.Dry then
        begin
          if Plain then
            PadLevel := Level
          else
          begin
            EventDynamic(Event, 0, StartDb, Unused);
            PadLevel := Level * DbGain(StartDb);
          end;
          if ChordPos < 0 then
            AddPadNote(Render, Render.Canvases.Groups[GroupPos], Track, Part, Pitches, csSynthNoSubNote, Event, PadLevel)
          else
            AddPadNote(Render, Render.Canvases.Groups[GroupPos], Track, Part, Pitches,
              SynthSubNote(Score.Sections[SectionIndex].Chords[ChordPos]), Event, PadLevel);
        end;
        Continue;
      end;
      SampleCount := SynthSampleCount(Event.Length / csSynthRate, SettingOr(Instrument, Settings, 'ring', 0.0));
      Scale := Level * Event.Gain / Sqrt(Length(Pitches));
      if Instrument.Seeded then SeedText := Format('studio:%d:%s', [Score.Seed, Track.Name]) else SeedText := '';
      if Length(Event.Slurred) > 0 then
        Phrase := EventPhrase(Voicer, Score, SectionIndex, Part, Event, Pitches[0], Settings, Instrument);
      if Render.Dry or not Heard then Continue;
      for PitchPos := 0 to High(Pitches) do
      begin
        Pitch := Pitches[PitchPos];
        if Plain then Sound := Note(Settings) else Sound := Expressive(Instrument, Settings, Event, SampleCount, @Note);
        AddSound(Render.Job.Layout, Render.Canvases.Groups[GroupPos], Event.Start, Sound, Scale, Pan);
      end;
      // Long notes keep large plans (render.py: none kept).
      if SampleCount > 4 * csSynthRate then SynthFFTRelease(Render.Fft);
    end;
  end;
end;

// A play: chords track: each chord held for its length, cross-faded into the next.
procedure RenderHeldChords(var Render: TTrackRender; const Track: TSynthTrack);
var
  Score: TSynthScore;
  Voicer: TSynthVoicer;
  SectionPos, PartPos, GroupPos, HeldPos, Span, FadeCount: integer;
  Held: TSynthHeldChords;
  Part: TSynthTrackPart;
  Instrument: TSynthInstrument;
  Level: Double;
  First: Int64;
  SeedText: string;
  Waves: TSynthPadLayers;
begin
  Score := Render.Job.Score;
  SynthVoicerInit(Voicer);
  Span := 0;
  for SectionPos := 0 to High(Score.Sections) do
  begin
    Render.Job.Report(Render.TrackPos, 0.9 * SectionPos / Length(Score.Sections));
    PartPos := SynthPartPos(Track, SectionPos);
    if PartPos < 0 then
    begin
      Voicer.Previous := nil;
      Continue;
    end;
    Held := SynthHeldChords(Voicer, Render.Skipped, Score, Track, SectionPos);
    if Render.Dry then Continue;
    Part := Track.Parts[PartPos];
    Instrument := SynthPartInstrument(Track, Part);
    Level := Instrument.Level * DbGain(Part.VolumeDb);
    GroupPos := CanvasFor(Render, Part);
    for HeldPos := 0 to High(Held) do
    begin
      if Length(Held[HeldPos].Notes) = 0 then Continue;
      FadeCount := 2 * (integer(Min(Int64(SynthSampleCount(Instrument.SettingValue(Part.Settings, 'fade'))),
        Held[HeldPos].Length)) div 2);
      First := Held[HeldPos].Start - FadeCount div 2;
      SeedText := Format('studio:%d:%s:span%d', [Score.Seed, Track.Name, Span]);
      Inc(Span);
      if not Reaches(Render.Job.Layout, First, Held[HeldPos].Length + FadeCount) then Continue;
      Waves := PadWaves(Render, Instrument, Part.Settings, Held[HeldPos].Notes, Held[HeldPos].SubNote, SeedText);
      AddPadSound(Render, Render.Canvases.Groups[GroupPos], Part.Settings, Instrument, Waves, First,
        SynthCrossFadeWindow(Held[HeldPos].Length, FadeCount), Level, Part.Pan);
    end;
  end;
end;

// ----- a track's effects -------------------------------------------------------------------------

type
  // Coded by Claude (AI).
  TPieceCurveKind = (pckVolume, pckWidth);
  // Coded by Claude (AI).
  TPieceKnown = array of boolean;

function PartCurve(const Part: TSynthTrackPart; Kind: TPieceCurveKind): TSynthSectionCurve;
begin
  if Kind = pckVolume then Result := Part.VolumeCurve else Result := Part.Width;
end;

// Fills the samples not Known by numpy.interp between the known ones (held before the first and after the last).
procedure FillUnknown(var Values: TSynthSignal; const Known: TPieceKnown);
var
  SamplePos, Before, After, FirstKnown: integer;
  Slope: Double;
begin
  FirstKnown := -1;
  for SamplePos := 0 to High(Known) do
    if Known[SamplePos] then
    begin
      FirstKnown := SamplePos;
      Break;
    end;
  if FirstKnown < 0 then Exit;
  for SamplePos := 0 to FirstKnown - 1 do Values[SamplePos] := Values[FirstKnown];
  Before := FirstKnown;
  SamplePos := FirstKnown + 1;
  while SamplePos <= High(Known) do
  begin
    if Known[SamplePos] then
    begin
      Before := SamplePos;
      Inc(SamplePos);
      Continue;
    end;
    After := SamplePos;
    while (After <= High(Known)) and not Known[After] do Inc(After);
    if After > High(Known) then
    begin
      for SamplePos := SamplePos to High(Known) do Values[SamplePos] := Values[Before];
      Exit;
    end;
    Slope := (Values[After] - Values[Before]) / (After - Before);
    for SamplePos := SamplePos to After - 1 do Values[SamplePos] := Slope * (SamplePos - Before) + Values[Before];
    SamplePos := After;
  end;
end;

{ The track's curve of Kind over the piece (Default where a part has none, the neighbours'
  values where it rests), smoothed; nil when no part has one (render.py _piece_curve). }
function PieceCurve(const Score: TSynthScore; const Track: TSynthTrack; Kind: TPieceCurveKind;
  DefaultValue: Double): TSynthSignal;
var
  PartPos, SectionPos, SamplePos: integer;
  Values, Section: TSynthSignal;
  Known: TPieceKnown;
  Start, Count: Int64;
  Curve: TSynthSectionCurve;

  function HasCurve(const Part: TSynthTrackPart): boolean;
  begin
    Result := Length(PartCurve(Part, Kind).Points) > 0;
  end;

begin
  Result := nil;
  if not AnyPart(Track, @HasCurve) then Exit;
  SetLength(Values, SynthScoreSamples(Score));
  SetLength(Known, Length(Values));
  for SectionPos := 0 to High(Score.Sections) do
  begin
    PartPos := SynthPartPos(Track, SectionPos);
    if PartPos < 0 then Continue;
    Start := SectionStart(Score, SectionPos);
    Count := SectionSamples(Score, SectionPos);
    Curve := PartCurve(Track.Parts[PartPos], Kind);
    if Length(Curve.Points) > 0 then
    begin
      Section := SynthCurveSamples(Curve, Count, Score.Bar);
      for SamplePos := 0 to Count - 1 do Values[Start + SamplePos] := Section[SamplePos];
    end
    else
      for SamplePos := 0 to Count - 1 do Values[Start + SamplePos] := DefaultValue;
    for SamplePos := 0 to Count - 1 do Known[Start + SamplePos] := True;
  end;
  FillUnknown(Values, Known);
  Known := nil;
  Result := SynthCurveSmoothed(Values, csSynthSmoothSeconds, Score.Loop);
end;

{ The track's low-pass (IsLowpass) or high-pass cutoff over the piece (smoothed in octaves)
  and the share that passes unfiltered (1 where a part plays without it, smoothed). }
function FilterCurve(const Score: TSynthScore; const Track: TSynthTrack; IsLowpass: boolean;
  out Cutoff, Unfiltered: TSynthSignal): boolean;
var
  PartPos, SectionPos, SamplePos: integer;
  Section: TSynthSignal;
  Known: TPieceKnown;
  Start, Count: Int64;
  Curve: TSynthSectionCurve;

  function PartFilter(const Part: TSynthTrackPart): TSynthSectionCurve;
  begin
    if IsLowpass then Result := Part.Lowpass else Result := Part.Highpass;
  end;

  function HasFilter(const Part: TSynthTrackPart): boolean;
  begin
    Result := Length(PartFilter(Part).Points) > 0;
  end;

begin
  Cutoff := nil;
  Unfiltered := nil;
  Result := AnyPart(Track, @HasFilter);
  if not Result then Exit;
  SetLength(Cutoff, SynthScoreSamples(Score));
  SetLength(Unfiltered, Length(Cutoff));
  SetLength(Known, Length(Cutoff));
  for SectionPos := 0 to High(Score.Sections) do
  begin
    PartPos := SynthPartPos(Track, SectionPos);
    if PartPos < 0 then Continue;
    Start := SectionStart(Score, SectionPos);
    Count := SectionSamples(Score, SectionPos);
    Curve := PartFilter(Track.Parts[PartPos]);
    if Length(Curve.Points) = 0 then
      for SamplePos := 0 to Count - 1 do Unfiltered[Start + SamplePos] := 1.0
    else
    begin
      Section := SynthCurveSamples(Curve, Count, Score.Bar, True);
      for SamplePos := 0 to Count - 1 do
      begin
        Cutoff[Start + SamplePos] := Section[SamplePos];
        Known[Start + SamplePos] := True;
      end;
    end;
  end;
  FillUnknown(Cutoff, Known);
  Known := nil;
  for SamplePos := 0 to High(Cutoff) do Cutoff[SamplePos] := Ln(Cutoff[SamplePos]);
  Cutoff := SynthCurveSmoothed(Cutoff, csSynthSmoothSeconds, Score.Loop);
  for SamplePos := 0 to High(Cutoff) do Cutoff[SamplePos] := Exp(Cutoff[SamplePos]);
  Unfiltered := SynthCurveSmoothed(Unfiltered, csSynthSmoothSeconds, Score.Loop);
end;

function StartGain(const Event: TSynthStepEvent): Double;
var
  Db: Double;
begin
  if Length(Event.Levels) > 0 then Db := Event.Levels[0].Level + Event.Step.Burst else Db := 0;
  if Db <> 0 then Result := DbGain(Db) else Result := 1.0;
end;

function FindTrack(const Score: TSynthScore; const TrackName: string): integer;
begin
  Result := 0;
  while (Result < Length(Score.Tracks)) and (Score.Tracks[Result].Name <> TrackName) do Inc(Result);
  if Result = Length(Score.Tracks) then
    raise ESynthRenderRefused.Create('tracks: no track ''' + TrackName + ''' to duck under.');
end;

type
  // Coded by Claude (AI).
  THitTimes = record
    Times: array of Int64;
    Levels: TSynthSignal;
  end;

{ When track TargetName sounds (its hits and notes, its chords for play: chords), or every
  beat for 'beat', with each hit's level (render.py _hit_times). }
function TrackHitTimes(const Score: TSynthScore; const TargetName: string): THitTimes;
var
  Count, SectionPos, PartPos, TrackPos, ChordPos, EventPos: integer;
  T: Int64;
  Events: TSynthStepEvents;
  Track: TSynthTrack;

  procedure AddTime(Time: Int64; Level: Double);
  begin
    if Count = Length(Result.Times) then
    begin
      SetLength(Result.Times, 2 * Count + 16);
      SetLength(Result.Levels, 2 * Count + 16);
    end;
    Result.Times[Count] := Time;
    Result.Levels[Count] := Level;
    Inc(Count);
  end;

begin
  Result := Default(THitTimes);
  Count := 0;
  if TargetName = 'beat' then
  begin
    T := 0;
    while T < SynthScoreSamples(Score) do
    begin
      AddTime(T, 1.0);
      Inc(T, Score.Beat);
    end;
  end
  else
  begin
    TrackPos := FindTrack(Score, TargetName);
    Track := Score.Tracks[TrackPos];
    for SectionPos := 0 to High(Score.Sections) do
    begin
      PartPos := SynthPartPos(Track, SectionPos);
      if PartPos < 0 then Continue;
      if Track.PlayChords then
        for ChordPos := 0 to High(Score.Sections[SectionPos].Chords) do
          AddTime(Score.Sections[SectionPos].Chords[ChordPos].Start, 1.0)
      else
      begin
        Events := SynthSectionStepEvents(Score, SectionPos, Track.Parts[PartPos].Steps, Track.Parts[PartPos].Accent);
        for EventPos := 0 to High(Events) do AddTime(Events[EventPos].Start, Events[EventPos].Gain * StartGain(Events[EventPos]));
      end;
    end;
  end;
  SetLength(Result.Times, Count);
  SetLength(Result.Levels, Count);
end;

// The track's side-chain gain over the piece, nil when it never ducks (render.py _duck_gain).
function DuckGain(const Score: TSynthScore; const Track: TSynthTrack): TSynthSignal;
var
  PartPos, SectionPos, HitPos, SamplePos: integer;
  Dips, Dip, Scaled: TSynthSignal;
  Hits: THitTimes;
  First, Last, PieceSamples, EndPos: Int64;

  function Ducks(const Part: TSynthTrackPart): boolean;
  begin
    Result := Part.Duck.IsOn;
  end;

begin
  Result := nil;
  if not AnyPart(Track, @Ducks) then Exit;
  PieceSamples := SynthScoreSamples(Score);
  SetLength(Dips, PieceSamples);
  for SectionPos := 0 to High(Score.Sections) do
  begin
    PartPos := SynthPartPos(Track, SectionPos);
    if (PartPos < 0) or not Track.Parts[PartPos].Duck.IsOn then Continue;
    First := SectionStart(Score, SectionPos);
    Last := First + SectionSamples(Score, SectionPos);
    with Track.Parts[PartPos].Duck do
    begin
      Dip := SynthDuckDip(Depth, Release, 2 * Score.Beat);
      Hits := TrackHitTimes(Score, Target);
      for HitPos := 0 to High(Hits.Times) do
      begin
        if (Hits.Times[HitPos] < First) or (Hits.Times[HitPos] >= Last) then Continue;
        if Follow and (Hits.Levels[HitPos] <> 1.0) then
        begin
          SetLength(Scaled, Length(Dip));
          for SamplePos := 0 to High(Dip) do Scaled[SamplePos] := Dip[SamplePos] * Hits.Levels[HitPos];
        end
        else
          Scaled := Dip;
        if Score.Loop then
          SynthCircularAdd(Dips, Hits.Times[HitPos], Scaled)
        else
        begin
          EndPos := Min(Hits.Times[HitPos] + Length(Scaled), PieceSamples);
          for SamplePos := 0 to EndPos - Hits.Times[HitPos] - 1 do
            Dips[Hits.Times[HitPos] + SamplePos] := Dips[Hits.Times[HitPos] + SamplePos] + Scaled[SamplePos];
        end;
      end;
    end;
  end;
  for SamplePos := 0 to High(Dips) do Dips[SamplePos] := EnsureRange(1.0 - Dips[SamplePos], 0.0, 1.0);
  Result := Dips;
end;

// The track's gate over the piece, nil when it never gates (render.py _gate_gain).
function GateGain(const Score: TSynthScore; const Track: TSynthTrack): TSynthSignal;
var
  PartPos, SectionPos, EventPos, SamplePos, OpenCount: integer;
  Gain, Opened, Window: TSynthSignal;
  Events: TSynthStepEvents;
  Start, Count, At, EndPos: Int64;
  WindowLevel: Double;

  function Gates(const Part: TSynthTrackPart): boolean;
  begin
    Result := Part.Gate.IsOn;
  end;

begin
  Result := nil;
  if not AnyPart(Track, @Gates) then Exit;
  SetLength(Gain, SynthScoreSamples(Score));
  for SamplePos := 0 to High(Gain) do Gain[SamplePos] := 1.0;
  for SectionPos := 0 to High(Score.Sections) do
  begin
    PartPos := SynthPartPos(Track, SectionPos);
    if (PartPos < 0) or not Track.Parts[PartPos].Gate.IsOn then Continue;
    Start := SectionStart(Score, SectionPos);
    Count := SectionSamples(Score, SectionPos);
    Opened := nil;
    SetLength(Opened, Count);
    with Track.Parts[PartPos].Gate do
    begin
      Events := SynthSectionStepEvents(Score, SectionPos, Steps, nil);
      for EventPos := 0 to High(Events) do
      begin
        OpenCount := integer(Max(Events[EventPos].Length - Round((1 - Duty) * Events[EventPos].UnitLength), Int64(1)));
        if Events[EventPos].Gain >= 1 then WindowLevel := 1.0 else WindowLevel := csSynthGateSoft;
        Window := SynthGateWindow(OpenCount, WindowLevel);
        At := Events[EventPos].Start - Start;
        EndPos := Min(At + Length(Window), Count);
        for SamplePos := 0 to EndPos - At - 1 do
          Opened[At + SamplePos] := Max(Opened[At + SamplePos], Window[SamplePos]);
      end;
      for SamplePos := 0 to Count - 1 do Gain[Start + SamplePos] := Floor + (1 - Floor) * Opened[SamplePos];
    end;
  end;
  Result := SynthCurveSmoothed(Gain, csSynthGateAttack, Score.Loop);
end;

{ A track with effects (render.py _render_bus): its canvases' echoes and reverb added and
  summed, then its filters, gate, ducking, volume curve and width along the piece. }
function FinishBus(var Render: TTrackRender; const Track: TSynthTrack): TSynthChannels;
var
  Score: TSynthScore;
  Layout: TCanvasLayout;
  GroupPos, ChannelPos, SamplePos, KindPos: integer;
  Group, Filtered: TSynthChannels;
  Cutoff, Unfiltered, Gain, Curve: TSynthSignal;
  AnyUnfiltered: boolean;
begin
  Score := Render.Job.Score;
  Layout := Render.Job.Layout;
  Result := nil;
  with Render.Canvases do
    for GroupPos := 0 to High(Groups) do
    begin
      Group := Groups[GroupPos];
      Groups[GroupPos] := nil;
      if Echoes[GroupPos].IsOn then SynthAddEchoes(Group, Echoes[GroupPos], Score.Beat, Layout.Wrap);
      if Reverbs[GroupPos].IsOn then
      begin
        SynthAddReverb(Render.Fft, Group, Reverbs[GroupPos], Layout.Wrap,
          Format('studio:%d:%s:reverb%d', [Score.Seed, Track.Name, GroupPos]));
        SynthFFTRelease(Render.Fft);
      end;
      if Result = nil then Result := Group else AddChannels(Result, Group);
      Group := nil;
      Render.Job.Report(Render.TrackPos, 0.9 + 0.05 * (GroupPos + 1) / Length(Groups));
    end;
  if Result = nil then Result := StereoZeros(Layout.Size);
  for KindPos := 0 to 1 do
  begin
    if not FilterCurve(Score, Track, KindPos = 0, Cutoff, Unfiltered) then Continue;
    Cutoff := Stretched(Layout, Cutoff);
    Unfiltered := Stretched(Layout, Unfiltered);
    Filtered := SynthSweptFiltered(Render.Fft, Result, Cutoff, KindPos = 0);
    SynthFFTRelease(Render.Fft);
    Cutoff := nil;
    AnyUnfiltered := False;
    for SamplePos := 0 to High(Unfiltered) do
      if Unfiltered[SamplePos] <> 0 then
      begin
        AnyUnfiltered := True;
        Break;
      end;
    if AnyUnfiltered then
      for ChannelPos := 0 to 1 do
        for SamplePos := 0 to High(Unfiltered) do
          Filtered[ChannelPos][SamplePos] := Filtered[ChannelPos][SamplePos] * (1 - Unfiltered[SamplePos]) +
            Result[ChannelPos][SamplePos] * Unfiltered[SamplePos];
    Result := Filtered;
    Filtered := nil;
    Unfiltered := nil;
    Render.Job.Report(Render.TrackPos, 0.97);
  end;
  SetLength(Gain, Layout.Size);
  for SamplePos := 0 to High(Gain) do Gain[SamplePos] := 1.0;
  for KindPos := 0 to 1 do
  begin
    if KindPos = 0 then Curve := GateGain(Score, Track) else Curve := DuckGain(Score, Track);
    if Curve = nil then Continue;
    Curve := Stretched(Layout, Curve);
    for SamplePos := 0 to High(Gain) do Gain[SamplePos] := Gain[SamplePos] * Curve[SamplePos];
  end;
  Curve := PieceCurve(Score, Track, pckVolume, 0.0);
  if Curve <> nil then
  begin
    for SamplePos := 0 to High(Curve) do Curve[SamplePos] := Power(10.0, Curve[SamplePos] / 20);
    Curve := Stretched(Layout, Curve);
    for SamplePos := 0 to High(Gain) do Gain[SamplePos] := Gain[SamplePos] * Curve[SamplePos];
  end;
  Curve := nil;
  for ChannelPos := 0 to 1 do
    for SamplePos := 0 to High(Gain) do Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] * Gain[SamplePos];
  Gain := nil;
  Curve := PieceCurve(Score, Track, pckWidth, 1.0);
  if Curve <> nil then SynthWiden(Result, Stretched(Layout, Curve));
end;

// Raises ESynthRenderRefused when Score is over the limits or Options' bars are not in it.
procedure CheckRenderable(const Score: TSynthScore; const Options: TSynthRenderOptions);
var
  Problem: string;
begin
  Problem := SynthRenderLimitProblem(Score);
  if Problem <> '' then raise ESynthRenderRefused.Create(Problem);
  if Options.HasBars and not ((Options.Bars.FirstBar >= 0) and (Options.Bars.FirstBar < Options.Bars.EndBar) and
    (Options.Bars.EndBar <= SynthScoreBars(Score))) then
    raise ESynthRenderRefused.Create(Format('bars: %d to %d is not a range of the score''s bars 1 to %d.',
      [Options.Bars.FirstBar + 1, Options.Bars.EndBar, SynthScoreBars(Score)]));
end;

// Track TrackPos alone on its own canvas (Job.Layout), before the master filter; its notes left out go to Skipped.
function RenderTrack(Job: TRenderJob; TrackPos: integer; out Skipped: TSynthSkippedNotes): TSynthChannels;
var
  Render: TTrackRender;
  Track: TSynthTrack;
begin
  Render := Default(TTrackRender);
  Render.Job := Job;
  Render.TrackPos := TrackPos;
  // The cache holds at most a canvas channel's samples (render.py: a drum cache per track, notes kept by 48).
  Render.Cache := TTrackSoundCache.Create(Job.Layout.Size);
  try
    Track := Job.Score.Tracks[TrackPos];
    Render.Canvases.UsesBus := TrackUsesBus(Track);
    Job.Report(TrackPos, 0, True);
    if Track.PlayChords then RenderHeldChords(Render, Track) else RenderHits(Render, Track);
    Render.Cache.Free;
    Render.Cache := nil;
    SynthFFTRelease(Render.Fft);
    if Render.Canvases.UsesBus then
      Result := FinishBus(Render, Track)
    else if Length(Render.Canvases.Groups) > 0 then
      Result := Render.Canvases.Groups[0]
    else
      Result := StereoZeros(Job.Layout.Size);
    Render.Canvases.Groups := nil;
    Skipped := Render.Skipped;
    Job.Report(TrackPos, 1, True);
  finally
    Render.Cache.Free;
    SynthFFTRelease(Render.Fft);
  end;
end;

function SynthRenderTrackStem(const Score: TSynthScore; TrackPos: integer; const Options: TSynthRenderOptions): TSynthTrackStem;
var
  Job: TRenderJob;
begin
  Result := Default(TSynthTrackStem);
  CheckRenderable(Score, Options);
  Job := TRenderJob.Create(Score, Options);
  try
    Job.Layout := MakeLayout(Score, Options.HasBars, Options.Bars);
    Result.Name := Score.Tracks[TrackPos].Name;
    Result.Before := Job.Layout.Before;
    Result.Offset := Job.Layout.Offset;
    Result.Channels := RenderTrack(Job, TrackPos, Result.Skipped);
  finally
    Job.Free;
  end;
end;

// ----- the piece ---------------------------------------------------------------------------------

function SynthDefaultRenderOptions: TSynthRenderOptions;
begin
  Result := Default(TSynthRenderOptions);
  Result.ThreadCount := 1;
end;

function SynthRenderLimitProblem(const Score: TSynthScore): string;
var
  Bars: integer;
  Seconds: Double;
begin
  Result := '';
  Bars := SynthScoreBars(Score);
  Seconds := SynthScoreSamples(Score) / csSynthRate;
  if Bars > csSynthMaxBars then
    Result := Format('The score has %d bars; the renderer plays at most %d.', [Bars, csSynthMaxBars])
  else if Seconds > csSynthMaxSeconds then
    Result := Format('The piece lasts %.0f s; the renderer plays at most %.0f s.', [Seconds, csSynthMaxSeconds])
  else if Bars = 0 then
    Result := 'The score has no bars.';
end;

procedure AddSkipped(var Target: TSynthSkippedNotes; const Added: TSynthSkippedNotes);
var
  EntryPos, NotePos: integer;
begin
  for EntryPos := 0 to High(Added.TrackNames) do
    for NotePos := 0 to High(Added.Notes[EntryPos]) do
      SynthAudible(Target, Added.TrackNames[EntryPos], Added.SectionIndexes[EntryPos],
        TSynthIntegerArray.Create(Added.Notes[EntryPos][NotePos]));
end;

function SynthSkippedWarnings(const Score: TSynthScore; const Skipped: TSynthSkippedNotes): TStringArray;
var
  EntryPos, Count: integer;
  Low, High: integer;
  Which, Hz, Plural: string;
begin
  Result := nil;
  SetLength(Result, Length(Skipped.TrackNames));
  for EntryPos := 0 to System.High(Skipped.TrackNames) do
  begin
    Count := Length(Skipped.Notes[EntryPos]);
    Low := MinIntValue(Skipped.Notes[EntryPos]);
    High := MaxIntValue(Skipped.Notes[EntryPos]);
    if Low = High then
    begin
      Which := SynthNoteName(Low);
      Hz := Format('%.0f', [SynthNoteHz(Low)]);
    end
    else
    begin
      Which := SynthNoteName(Low) + ' to ' + SynthNoteName(High);
      Hz := Format('%.0f-%.0f', [SynthNoteHz(Low), SynthNoteHz(High)]);
    end;
    if Count <> 1 then Plural := 's' else Plural := '';
    Result[EntryPos] := Format('tracks.%s: %d note%s in section ''%s'' left out (%s, %s Hz; Synth plays %.0f Hz to %.0f kHz): ' +
      'change the track''s octave or transpose', [Skipped.TrackNames[EntryPos], Count, Plural,
      Score.Sections[Skipped.SectionIndexes[EntryPos]].Name, Which, Hz, csSynthLowestHz, csSynthHighestHz / 1000]);
  end;
end;

function SynthRangeWarnings(const Score: TSynthScore): TStringArray;
type
  // Coded by Claude (AI).
  TOutside = record
    InstrumentName: string;
    Below: boolean;
    Pitches: array of integer;
    SectionNames: TStringArray;
  end;
var
  TrackPos, RangePos, EventPos, SlurredPos, PitchPos, OutsidePos, NotePos, Count, LowNote, HighNote, Pitch, Best: integer;
  Track: TSynthTrack;
  StepEvents: TSynthTrackStepEvents;
  Voicer: TSynthVoicer;
  Part: TSynthTrackPart;
  Instrument: TSynthInstrument;
  Event: TSynthStepEvent;
  Step: TSynthStep;
  Offset: Int64;
  Pitches: TSynthIntegerArray;
  Outside: array of TOutside;
  Sections: TStringList;
  SectionIndex: integer;
  Plural, Where, Extreme, More: string;
begin
  Result := nil;
  for TrackPos := 0 to High(Score.Tracks) do
  begin
    Track := Score.Tracks[TrackPos];
    if Track.PlayChords then Continue;
    SynthVoicerInit(Voicer);
    Outside := nil;
    StepEvents := SynthTrackStepEvents(Score, Track);
    for RangePos := 0 to High(StepEvents.SectionIndexes) do
    begin
      SectionIndex := StepEvents.SectionIndexes[RangePos];
      Part := Track.Parts[StepEvents.PartPositions[RangePos]];
      Instrument := SynthPartInstrument(Track, Part);
      if Instrument.Kind = sikDrum then Continue;
      if Instrument.RangeLow <> '' then
      begin
        LowNote := SynthNoteNumber(Instrument.RangeLow);
        HighNote := SynthNoteNumber(Instrument.RangeHigh);
      end;
      for EventPos := StepEvents.FirstEvents[RangePos] to StepEvents.FirstEvents[RangePos] +
        StepEvents.EventCounts[RangePos] - 1 do
      begin
        Event := StepEvents.Events[EventPos];
        for SlurredPos := -1 to High(Event.Slurred) do
        begin
          if SlurredPos < 0 then
          begin
            Offset := 0;
            Step := Event.Step;
          end
          else
          begin
            Offset := Event.Slurred[SlurredPos].Offset;
            Step := Event.Slurred[SlurredPos].Step;
          end;
          Pitches := SynthVoicerPitches(Voicer, Score, SectionIndex,
            SynthChordPosAt(Score.Sections[SectionIndex], Event.Start + Offset), Step, Part);
          if Instrument.RangeLow = '' then Continue;
          for PitchPos := 0 to High(Pitches) do
          begin
            Pitch := Pitches[PitchPos];
            if (Pitch >= LowNote) and (Pitch <= HighNote) then Continue;
            OutsidePos := 0;
            while (OutsidePos < Length(Outside)) and ((Outside[OutsidePos].InstrumentName <> Instrument.Name) or
              (Outside[OutsidePos].Below <> (Pitch < LowNote))) do Inc(OutsidePos);
            if OutsidePos = Length(Outside) then
            begin
              SetLength(Outside, OutsidePos + 1);
              Outside[OutsidePos].InstrumentName := Instrument.Name;
              Outside[OutsidePos].Below := Pitch < LowNote;
            end;
            NotePos := Length(Outside[OutsidePos].SectionNames);
            SetLength(Outside[OutsidePos].SectionNames, NotePos + 1);
            SetLength(Outside[OutsidePos].Pitches, NotePos + 1);
            Outside[OutsidePos].SectionNames[NotePos] := Score.Sections[SectionIndex].Name;
            Outside[OutsidePos].Pitches[NotePos] := Pitch;
          end;
        end;
      end;
    end;
    for OutsidePos := 0 to High(Outside) do
      with Outside[OutsidePos] do
      begin
        // Python's min / max of (pitch, section name) tuples.
        Best := 0;
        for NotePos := 1 to High(Pitches) do
          if Below then
          begin
            if (Pitches[NotePos] < Pitches[Best]) or ((Pitches[NotePos] = Pitches[Best]) and
              (SectionNames[NotePos] < SectionNames[Best])) then Best := NotePos;
          end
          else if (Pitches[NotePos] > Pitches[Best]) or ((Pitches[NotePos] = Pitches[Best]) and
            (SectionNames[NotePos] > SectionNames[Best])) then Best := NotePos;
        Sections := TStringList.Create;
        try
          for NotePos := 0 to High(SectionNames) do
            if Sections.IndexOf(SectionNames[NotePos]) < 0 then Sections.Add(SectionNames[NotePos]);
          Count := Sections.Count;
        finally
          Sections.Free;
        end;
        Instrument := SynthInstrumentNamed(InstrumentName);
        if Length(Pitches) <> 1 then Plural := 's' else Plural := '';
        if Below then Where := 'below' else Where := 'above';
        if Below then Extreme := 'lowest' else Extreme := 'highest';
        if Count = 1 then More := '' else More := Format(' (%d sections)', [Count]);
        SetLength(Result, Length(Result) + 1);
        Result[High(Result)] := Format('tracks.%s: %d note%s %s the written range of %s (%s to %s): the %s is %s in section ''%s''%s; ' +
          'they are played, but the instrument is not made for them: change the notes, the octave, or the instrument',
          [Track.Name, Length(Pitches), Plural, Where, InstrumentName, Instrument.RangeLow, Instrument.RangeHigh,
          Extreme, SynthNoteName(Pitches[Best]), SectionNames[Best], More]);
      end;
  end;
end;

function SynthParseBarRange(const Text: string; const Score: TSynthScore): TSynthBarRange;
var
  Value, FirstText, LastText, Names: string;
  SectionPos, DashPos, FirstBar, LastBar, Bars: integer;

  function Digits(const S: string): boolean;
  var
    CharPos: integer;
  begin
    Result := S <> '';
    for CharPos := 1 to Length(S) do
      if not (S[CharPos] in ['0'..'9']) then Exit(False);
  end;

begin
  Value := Trim(Text);
  for SectionPos := 0 to High(Score.Sections) do
    if Score.Sections[SectionPos].Name = Value then
    begin
      Result.FirstBar := Score.Sections[SectionPos].FirstBar;
      Result.EndBar := Score.Sections[SectionPos].FirstBar + Score.Sections[SectionPos].Bars;
      Exit;
    end;
  DashPos := Pos('-', Value);
  if DashPos > 0 then
  begin
    FirstText := Trim(Copy(Value, 1, DashPos - 1));
    LastText := Trim(Copy(Value, DashPos + 1, Length(Value)));
  end
  else
  begin
    FirstText := Value;
    LastText := Value;
  end;
  if not (Digits(FirstText) and Digits(LastText)) or (Length(FirstText) > 9) or (Length(LastText) > 9) then
  begin
    Names := '';
    for SectionPos := 0 to High(Score.Sections) do
    begin
      if SectionPos > 0 then Names := Names + ', ';
      Names := Names + Score.Sections[SectionPos].Name;
    end;
    raise ESynthRenderRefused.Create('write a range of bars like 33-48, one bar like 33, or a section''s name (' +
      Names + '); got ''' + Text + '''');
  end;
  FirstBar := StrToInt(FirstText);
  LastBar := StrToInt(LastText);
  Bars := SynthScoreBars(Score);
  if not ((1 <= FirstBar) and (FirstBar <= LastBar) and (LastBar <= Bars)) then
    raise ESynthRenderRefused.Create(Format('''%s'' is not in the score, which has bars 1 to %d; give FIRST-LAST with ' +
      '1 <= FIRST <= LAST <= %d', [Text, Bars, Bars]));
  Result.FirstBar := FirstBar - 1;
  Result.EndBar := LastBar;
end;

// Channels cut (or padded with silence) to EndPos samples with 5 ms and 50 ms fades; in place.
procedure CutWithFades(var Channels: TSynthChannels; EndPos: Int64);
var
  SamplePos, ChannelPos, FadeIn, FadeOut, OldCount: integer;
  Ramp: TSynthSignal;
begin
  FadeIn := SynthSampleCount(0.005);
  FadeOut := SynthSampleCount(0.05);
  Ramp := SynthLinspace(0.0, 1.0, FadeIn);
  for ChannelPos := 0 to 1 do
  begin
    OldCount := Length(Channels[ChannelPos]);
    SetLength(Channels[ChannelPos], EndPos);
    if EndPos > OldCount then FillChar(Channels[ChannelPos][OldCount], (EndPos - OldCount) * SizeOf(Double), 0);
    for SamplePos := 0 to Min(FadeIn, EndPos) - 1 do
      Channels[ChannelPos][SamplePos] := Channels[ChannelPos][SamplePos] * Ramp[SamplePos];
    SynthLinearFadeOut(Channels[ChannelPos], FadeOut);
  end;
end;

// A one-shot cut where its tail falls silent (at least to BarEnd), with 5 ms and 50 ms fades; in place.
procedure CutOneShot(var Channels: TSynthChannels; BarEnd: Int64);
var
  Loudest, Threshold: Double;
  SampleCount, SamplePos, LastAudible: integer;
  EndPos: Int64;
begin
  SampleCount := Length(Channels[0]);
  Loudest := Max(SynthPeak(Channels[0]), SynthPeak(Channels[1]));
  if Loudest = 0 then Loudest := 1.0;
  Threshold := Loudest * 1e-4;
  LastAudible := -1;
  for SamplePos := SampleCount - 1 downto 0 do
    if Max(Abs(Channels[0][SamplePos]), Abs(Channels[1][SamplePos])) > Threshold then
    begin
      LastAudible := SamplePos;
      Break;
    end;
  EndPos := Max(BarEnd, Int64(LastAudible + 1));
  EndPos := Min(Int64(SampleCount), EndPos + SynthSampleCount(0.05));
  CutWithFades(Channels, EndPos);
end;

{ The master filter (high-pass and gentle low-pass, circular) and the cut of a one-shot: where its
  tails fall silent, or at CutAt samples when CutAt >= 0 (render.py _cut: a listening mix). }
procedure FinishPiece(var Fft: TSynthFFT; const Score: TSynthScore; const Layout: TCanvasLayout;
  var Piece: TSynthChannels; CutAt: Int64);
var
  ChannelPos, FirstPos, KeptCount: integer;
  Padded: TSynthSignal;

  function ToneGain(Hz: Double): Double;
  begin
    Result := SynthHighpassGain(Hz, Score.Highpass, 2) * SynthLowpassGain(Hz, Score.Lowpass, 2);
  end;

begin
  for ChannelPos := 0 to 1 do
  begin
    if Layout.Wrap then
    begin
      SynthFilterFoldedInPlace(Fft, Piece[ChannelPos], @ToneGain);
      Continue;
    end;
    // The canvas from its lead (the room before a whole piece is cut), one second of silence after it.
    FirstPos := Layout.Before - Layout.Lead;
    KeptCount := Length(Piece[ChannelPos]) - FirstPos;
    SetLength(Padded, KeptCount + csSynthRate);
    Move(Piece[ChannelPos][FirstPos], Padded[0], KeptCount * SizeOf(Double));
    FillChar(Padded[KeptCount], csSynthRate * SizeOf(Double), 0);
    Piece[ChannelPos] := nil;
    SynthFilterFoldedInPlace(Fft, Padded, @ToneGain);
    if Layout.Lead > 0 then Move(Padded[Layout.Lead], Padded[0], (KeptCount - Layout.Lead) * SizeOf(Double));
    SetLength(Padded, KeptCount - Layout.Lead);
    Piece[ChannelPos] := Padded;
    Padded := nil;
  end;
  SynthFFTRelease(Fft);
  if Layout.Wrap then Exit;
  if CutAt >= 0 then CutWithFades(Piece, CutAt) else CutOneShot(Piece, Layout.Length);
end;

function SynthScoreWarnings(const Score: TSynthScore): TStringArray;
var
  Job: TRenderJob;
  Render: TTrackRender;
  Skipped: TSynthSkippedNotes;
  TrackPos: integer;
begin
  Skipped := Default(TSynthSkippedNotes);
  Job := TRenderJob.Create(Score, SynthDefaultRenderOptions);
  try
    Job.Layout := MakeLayout(Score, False, Default(TSynthBarRange));
    for TrackPos := 0 to High(Score.Tracks) do
    begin
      Render := Default(TTrackRender);
      Render.Job := Job;
      Render.TrackPos := TrackPos;
      Render.Dry := True;
      if Score.Tracks[TrackPos].PlayChords then RenderHeldChords(Render, Score.Tracks[TrackPos])
      else RenderHits(Render, Score.Tracks[TrackPos]);
      AddSkipped(Skipped, Render.Skipped);
    end;
  finally
    Job.Free;
  end;
  Result := Concat(SynthSkippedWarnings(Score, Skipped), SynthRangeWarnings(Score));
end;

procedure TTrackThread.Execute;
var
  TrackPos: integer;
  Sound: TSynthChannels;
  Skipped: TSynthSkippedNotes;
  Waiting: boolean;
begin
  repeat
    Job.Lock.Acquire;
    try
      while (Job.NextTrack < Length(Job.Score.Tracks)) and Job.Kept[Job.NextTrack] do Inc(Job.NextTrack);
      if Job.Cancelled or (Job.NextTrack >= Length(Job.Score.Tracks)) then Exit;
      Waiting := Job.NextTrack >= Job.SummedCount + Job.Window;
      TrackPos := Job.NextTrack;
      if not Waiting then Inc(Job.NextTrack);
    finally
      Job.Lock.Release;
    end;
    if Waiting then
    begin
      Sleep(2);
      Continue;
    end;
    try
      Sound := RenderTrack(Job, TrackPos, Skipped);
      if Assigned(Job.Options.OnTrackRendered) then
        Job.Options.OnTrackRendered(TrackPos, Sound, Job.Layout.Before, Job.Layout.Length);
      Job.Lock.Acquire;
      try
        Job.Sounds[TrackPos] := Sound;
        Job.Skips[TrackPos] := Skipped;
        Job.Finished[TrackPos] := True;
      finally
        Job.Lock.Release;
      end;
      Sound := nil;
    except
      // The exception itself is kept (its class too) and raised again on the caller's thread.
      Job.Lock.Acquire;
      try
        if Job.Failure = nil then Job.Failure := TObject(AcquireExceptionObject);
        Job.Cancelled := True;
      finally
        Job.Lock.Release;
      end;
      Exit;
    end;
  until False;
end;

// Asks OnKeptStem for every track: Job.Kept, and the stems it gave in Job.Sounds and Job.Skips (Finished).
procedure TakeKeptStems(Job: TRenderJob);
var
  TrackPos, ChannelPos: integer;
  Stem: TSynthTrackStem;
  IsUsable: boolean;
begin
  SetLength(Job.Sounds, Length(Job.Score.Tracks));
  SetLength(Job.Skips, Length(Job.Score.Tracks));
  SetLength(Job.Finished, Length(Job.Score.Tracks));
  SetLength(Job.Kept, Length(Job.Score.Tracks));
  if not Assigned(Job.Options.OnKeptStem) then Exit;
  for TrackPos := 0 to High(Job.Score.Tracks) do
  begin
    Stem := Default(TSynthTrackStem);
    if not Job.Options.OnKeptStem(TrackPos, Stem) then Continue;
    // A stem of another canvas (other bars, another score) is rendered again instead.
    IsUsable := (Length(Stem.Channels) = 2) and (Stem.Before = Job.Layout.Before) and
      (Stem.Offset = Job.Layout.Offset);
    for ChannelPos := 0 to High(Stem.Channels) do
      IsUsable := IsUsable and (Length(Stem.Channels[ChannelPos]) = Job.Layout.Size);
    if not IsUsable then Continue;
    Job.Kept[TrackPos] := True;
    Job.Finished[TrackPos] := True;
    Job.TrackFractions[TrackPos] := 1;
    Job.Sounds[TrackPos] := Stem.Channels;
    Job.Skips[TrackPos] := Stem.Skipped;
  end;
end;

{ Track TrackPos's Sound into Piece and its notes left out into Skipped, after the hooks: OnStemRendered
  (rendered now), OnTrackRendered (kept: the renderer did not call it), OnTrackStem. }
procedure SumTrack(Job: TRenderJob; TrackPos: integer; const Sound: TSynthChannels;
  const TrackSkipped: TSynthSkippedNotes; var Piece: TSynthChannels; var Skipped: TSynthSkippedNotes);
var
  Stem: TSynthTrackStem;
begin
  if Job.Kept[TrackPos] then
  begin
    if Assigned(Job.Options.OnTrackRendered) then
      Job.Options.OnTrackRendered(TrackPos, Sound, Job.Layout.Before, Job.Layout.Length);
  end
  else if Assigned(Job.Options.OnStemRendered) then
  begin
    Stem.Name := Job.Score.Tracks[TrackPos].Name;
    Stem.Channels := Sound;
    Stem.Before := Job.Layout.Before;
    Stem.Offset := Job.Layout.Offset;
    Stem.Skipped := TrackSkipped;
    Job.Options.OnStemRendered(TrackPos, Stem);
  end;
  if Assigned(Job.Options.OnTrackStem) then
    Job.Options.OnTrackStem(TrackPos, Sound, Job.Layout.Before, Job.Layout.Length);
  AddChannels(Piece, Sound);
  AddSkipped(Skipped, TrackSkipped);
end;

{ Piece (its tracks summed) finished as the render's result: master filter, the cut of a one-shot,
  the level. HasWhole: at Whole's gain and length (loudness not measured: NaN). }
function FinishRender(Job: TRenderJob; var Piece: TSynthChannels; const Skipped: TSynthSkippedNotes;
  HasWhole: boolean; const Whole: TSynthMixFacts): TSynthRender;
var
  Fft: TSynthFFT;
  TrackPos: integer;
  Level: Double;
  CutAt: Int64;
begin
  Result := Default(TSynthRender);
  Fft := Default(TSynthFFT);
  try
    TrackPos := Length(Job.Score.Tracks);
    Job.Report(TrackPos, 0, True);
    Result.Warnings := Concat(SynthSkippedWarnings(Job.Score, Skipped), SynthRangeWarnings(Job.Score));
    if HasWhole then CutAt := Whole.SampleCount else CutAt := -1;
    FinishPiece(Fft, Job.Score, Job.Layout, Piece, CutAt);
    Job.Report(TrackPos, 0.5, True);
    if HasWhole then
    begin
      Result.Gain := Whole.Gain;
      Result.Loudness := NaN;
    end
    else
    begin
      Result.Gain := SynthMusicLevelGain(Fft, Piece, Level, True);
      if IsInfinite(Level) then Result.Loudness := Level else Result.Loudness := Level + 20 * Log10(Result.Gain);
    end;
    SynthFFTRelease(Fft);
    SynthFinishMusicInPlace(Piece, Result.Gain);
    Result.Peak := Max(SynthPeak(Piece[0]), SynthPeak(Piece[1]));
    Result.Facts := SynthScoreFacts(Job.Score);
    if Job.Options.HasBars then Result.FirstSample := Job.Layout.Offset else Result.FirstSample := 0;
    Job.Report(TrackPos, 1, True);
    Result.Channels := Piece;
  finally
    SynthFFTRelease(Fft);
  end;
end;

{ Renders the job's tracks on ThreadCount threads (TTrackThread) and adds them to Piece in
  score order; the caller's thread sums and calls OnProgress. }
procedure RenderTracksOnThreads(Job: TRenderJob; ThreadCount: integer; var Piece: TSynthChannels; var Skipped: TSynthSkippedNotes);
var
  Threads: array of TTrackThread;
  ThreadPos, TrackPos: integer;
  Sound: TSynthChannels;
  Ready, Failed, Completed: boolean;
  Failure: TObject;
begin
  Job.Window := ThreadCount;
  SetLength(Job.Sounds, Length(Job.Score.Tracks));
  SetLength(Job.Skips, Length(Job.Score.Tracks));
  SetLength(Job.Finished, Length(Job.Score.Tracks));
  SetLength(Threads, Min(ThreadCount, Length(Job.Score.Tracks)));
  Completed := False;
  try
    for ThreadPos := 0 to High(Threads) do
    begin
      Threads[ThreadPos] := TTrackThread.Create(True);
      Threads[ThreadPos].FreeOnTerminate := False;
      Threads[ThreadPos].Job := Job;
      Threads[ThreadPos].Start;
    end;
    Failed := False;
    for TrackPos := 0 to High(Job.Score.Tracks) do
    begin
      repeat
        Job.Lock.Acquire;
        try
          Failed := Job.Failure <> nil;
          Ready := Job.Finished[TrackPos];
          if Ready then
          begin
            Sound := Job.Sounds[TrackPos];
            Job.Sounds[TrackPos] := nil;
          end;
        finally
          Job.Lock.Release;
        end;
        if Failed then Break;
        if not Ready then
        begin
          Job.Publish(False);
          Sleep(2);
        end;
      until Ready;
      if Failed then Break;
      SumTrack(Job, TrackPos, Sound, Job.Skips[TrackPos], Piece, Skipped);
      Sound := nil;
      Job.Lock.Acquire;
      Job.SummedCount := TrackPos + 1;
      Job.Lock.Release;
      Job.Publish(False);
    end;
    Completed := not Failed;
  finally
    if not Completed then
    begin
      Job.Lock.Acquire;
      Job.Cancelled := True;
      Job.Lock.Release;
    end;
    for ThreadPos := 0 to High(Threads) do
      if Threads[ThreadPos] <> nil then
      begin
        Threads[ThreadPos].WaitFor;
        Threads[ThreadPos].Free;
      end;
  end;
  if Job.Failure <> nil then
  begin
    Failure := Job.Failure;
    Job.Failure := nil;
    raise Failure;
  end;
end;

function SynthRenderScore(const Score: TSynthScore; const Options: TSynthRenderOptions): TSynthRender;
var
  Job: TRenderJob;
  Piece, Sound: TSynthChannels;
  Skipped, TrackSkipped: TSynthSkippedNotes;
  ThreadCount, TrackPos: integer;
begin
  Result := Default(TSynthRender);
  CheckRenderable(Score, Options);
  Skipped := Default(TSynthSkippedNotes);
  Job := TRenderJob.Create(Score, Options);
  try
    Job.Layout := MakeLayout(Score, Options.HasBars, Options.Bars);
    TakeKeptStems(Job);
    Piece := StereoZeros(Job.Layout.Size);
    ThreadCount := Max(1, Options.ThreadCount);
    if ThreadCount = 1 then
      for TrackPos := 0 to High(Score.Tracks) do
      begin
        if Job.Kept[TrackPos] then
        begin
          Sound := Job.Sounds[TrackPos];
          TrackSkipped := Job.Skips[TrackPos];
          Job.Sounds[TrackPos] := nil;
        end
        else
        begin
          Sound := RenderTrack(Job, TrackPos, TrackSkipped);
          if Assigned(Options.OnTrackRendered) then
            Options.OnTrackRendered(TrackPos, Sound, Job.Layout.Before, Job.Layout.Length);
        end;
        SumTrack(Job, TrackPos, Sound, TrackSkipped, Piece, Skipped);
        Sound := nil;
      end
    else
      RenderTracksOnThreads(Job, ThreadCount, Piece, Skipped);
    Result := FinishRender(Job, Piece, Skipped, False, Default(TSynthMixFacts));
  finally
    Job.Free;
  end;
end;

function SynthMixTrackStems(const Score: TSynthScore; const Options: TSynthRenderOptions;
  Source: TSynthStemSourceEvent; const Whole: TSynthMixFacts): TSynthRender;
var
  Job: TRenderJob;
  Piece: TSynthChannels;
  Skipped: TSynthSkippedNotes;
  Stem: TSynthTrackStem;
  TrackPos, ChannelPos: integer;
begin
  CheckRenderable(Score, Options);
  Skipped := Default(TSynthSkippedNotes);
  Job := TRenderJob.Create(Score, Options);
  try
    Job.Layout := MakeLayout(Score, Options.HasBars, Options.Bars);
    Piece := StereoZeros(Job.Layout.Size);
    for TrackPos := 0 to High(Score.Tracks) do
    begin
      Stem := Default(TSynthTrackStem);
      if not Source(TrackPos, Stem) then Continue;
      for ChannelPos := 0 to 1 do
        if (Length(Stem.Channels) <> 2) or (Length(Stem.Channels[ChannelPos]) <> Job.Layout.Size) or
          (Stem.Before <> Job.Layout.Before) or (Stem.Offset <> Job.Layout.Offset) then
          raise ESynthRenderRefused.Create('mix: the stem of track ''' + Score.Tracks[TrackPos].Name +
            ''' is not on this score''s canvas.');
      AddChannels(Piece, Stem.Channels);
      AddSkipped(Skipped, Stem.Skipped);
      Stem := Default(TSynthTrackStem);
      Job.Report(TrackPos, 1, True);
    end;
    Result := FinishRender(Job, Piece, Skipped, True, Whole);
  finally
    Job.Free;
  end;
end;

procedure SynthWriteRenderWav(const FileName: string; const Render: TSynthRender);
begin
  SynthWriteWavFile(FileName, Render.Channels);
end;

end.
