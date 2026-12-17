(*
neuralsynthstems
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

// The fast re-render of the Synth studio (studio_app/stems.py): every track's stem
// is kept in memory under a key of exactly what its sound depends on, so that an
// edit renders again only the tracks it changed (SynthRenderScore's OnKeptStem
// gives the others) and mute / solo mix kept stems (SynthMixTrackStems). A track's
// sound depends on the score's shared data (every top-level key but title,
// description, master and tracks), its own spec and name, and, when it ducks under
// another track, when that track hits. A change of only a track's volume (one
// number for the whole track) scales its kept stem instead of rendering it. The
// level meters are each stem's power per csSynthMeterSeconds.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthstems;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}
{$MINFPCONSTPREC 64}

interface

uses
  Classes, SysUtils, Math, syncobjs, fpjson, neuralsynthdsp, neuralsynthscore, neuralsynthrender;

const
  // Bump when a stem of the same track would sound different (part of every track key).
  csSynthStemRenderVersion = 1;
  // Memory kept for stems, least recently used out first (stems.py STEM_CACHE_BYTES).
  csSynthStemCacheBytes: Int64 = Int64(768) shl 20;
  // A meter frame (seconds) and the quietest level a meter reports (dBFS).
  csSynthMeterSeconds: Double = 0.05;
  csSynthMeterFloorDb: Double = -60.0;

type
  { A track's stem key (24 hex digits) and, when its volume is one number for the whole
    track, the key of the same track without it (LevelKey, else '') and that volume. }
  // Coded by Claude (AI).
  TSynthTrackKey = record
    Key, LevelKey: string;
    VolumeDb: Double;
  end;
  TSynthTrackKeys = array of TSynthTrackKey;

  { A kept stem: the stem, its power per meter frame from the piece's start (the tail
    included), its LevelKey and VolumeDb (TSynthTrackKey's); IsScaled: made from another volume's stem. }
  // Coded by Claude (AI).
  TSynthKeptStem = record
    Stem: TSynthTrackStem;
    Power: TSynthSignal;
    LevelKey: string;
    VolumeDb: Double;
    IsScaled: boolean;
  end;

  { Stems by key in memory, the least recently used out past Budget bytes (never those of
    the KeepKeys given). Thread-safe; the stems handed out are shared, never changed. }
  // Coded by Claude (AI).
  TSynthStemCache = class
  private
    FLock: TCriticalSection;
    FKeys: TStringList;    // oldest first; Objects: the kept stems
    FLevels: TStringList;  // level key=key of a stem rendered (not scaled) at its volume
    FBudget: Int64;
    procedure TrimTo(Limit: Int64; const KeepKeys: TStringArray);
  public
    constructor Create(ABudget: Int64);
    destructor Destroy; override;
    function Find(const Key: string; out Kept: TSynthKeptStem): boolean;
    // A rendered stem of the same track at another volume.
    function FindAtLevel(const LevelKey: string; out Kept: TSynthKeptStem): boolean;
    procedure Put(const Key: string; const Kept: TSynthKeptStem; const KeepKeys: TStringArray);
    // Drops stems (not KeepKeys) until Bytes more fit in the budget: called before rendering.
    procedure MakeRoom(Bytes: Int64; const KeepKeys: TStringArray);
    function HeldBytes: Int64;
    property Budget: Int64 read FBudget;
  end;

  { The stems of one score in a TSynthStemCache (stems.py score_stems): KeptStem and StemRendered
    are SynthRenderScore's OnKeptStem and OnStemRendered (a kept stem at another volume is scaled);
    Powers: each track's meter power once given; RenderedNames, ScaledNames: what this object did. }
  // Coded by Claude (AI).
  TSynthScoreStems = class
  private
    FCache: TSynthStemCache;
    FScore: TSynthScore;
    FKeys: TSynthTrackKeys;
    FKeepKeys: TStringArray;  // the score's keys; empty when its stems do not fit the cache together
  public
    Powers: array of TSynthSignal;
    RenderedNames, ScaledNames: TStringArray;
    // ACache is not owned; AKeys: SynthTrackKeys of AScore.
    constructor Create(ACache: TSynthStemCache; const AScore: TSynthScore; const AKeys: TSynthTrackKeys);
    function KeptStem(TrackPos: integer; out Stem: TSynthTrackStem): boolean;
    procedure StemRendered(TrackPos: integer; const Stem: TSynthTrackStem);
    // Drops other stems so that the tracks not kept fit in the budget once rendered (before rendering).
    procedure MakeRoomForMissing;
  end;

{ The track's volume (dB) when it is one number for the whole track (written or 0, no section
  changing it, stems.py plain_volume); False otherwise. }
function SynthPlainVolume(Spec: TJSONData; out VolumeDb: Double): boolean;
{ Each track's key for the score's parsed JSON Data and the checked Score (in its track order);
  Stamp: the engine's build, part of every key. The same key, the same samples. }
function SynthTrackKeys(Data: TJSONData; const Score: TSynthScore; const Stamp: string): TSynthTrackKeys;
// The bytes one stem of Score takes (two channels of Double on its canvas).
function SynthStemBytes(const Score: TSynthScore): Int64;
function SynthKeptStemBytes(const Kept: TSynthKeptStem): Int64;
// Mean square of both channels per csSynthMeterSeconds from the piece's start (the last frame partial).
function SynthStemFramePower(const Stem: TSynthTrackStem): TSynthSignal;
// Stem kept under Key, with its frame power.
function SynthKeptStemOf(const Stem: TSynthTrackStem; const Key: TSynthTrackKey): TSynthKeptStem;
// Kept at Key's volume: every sample times the gain between the two volumes (stems.py at_volume).
function SynthKeptStemAtVolume(const Kept: TSynthKeptStem; const Key: TSynthTrackKey): TSynthKeptStem;
{ A stem's level per frame as heard (dBFS of its RMS times Gain: the mix's gain and the listening
  level), FrameCount long, at least csSynthMeterFloorDb, rounded to 0.1 dB. }
function SynthMeterLevels(const Power: TSynthSignal; FrameCount: integer; Gain: Double): TSynthSignal;

implementation

uses
  sha1, neuralsynthedit;

const
  csNotTrackInputs: array[0..3] of string = ('title', 'description', 'master', 'tracks');
  csHitKeys: array[0..4] of string = ('steps', 'accent', 'play', 'rest', 'only');
  csHitPartKeys: array[0..1] of string = ('steps', 'accent');

function IsOneOf(const Name: string; const Names: array of string): boolean;
var
  Listed: string;
begin
  for Listed in Names do
    if Listed = Name then Exit(True);
  Result := False;
end;

// Member Name of Node when Node is an object and the member is not null, else nil.
function MemberOf(Node: TJSONData; const Name: string): TJSONData;
begin
  Result := nil;
  if Node is TJSONObject then Result := TJSONObject(Node).Find(Name);
  if (Result <> nil) and (Result.JSONType = jtNull) then Result := nil;
end;

// The members of Spec named in Names, copied (an object; Spec itself copied when it is not one).
function Subset(Spec: TJSONData; const Names: array of string): TJSONData;
var
  Name: string;
  SpecObject: TJSONObject;
begin
  if not (Spec is TJSONObject) then
  begin
    if Spec = nil then Exit(TJSONNull.Create);
    Exit(Spec.Clone);
  end;
  SpecObject := TJSONObject(Spec);
  Result := TJSONObject.Create;
  for Name in Names do
    if SpecObject.Find(Name) <> nil then TJSONObject(Result).Add(Name, SpecObject.Find(Name).Clone);
end;

// The part of a track's spec that decides when it hits (what a duck under it follows).
function HitInputs(Spec: TJSONData): TJSONData;
var
  Sections: TJSONData;
  Parts: TJSONObject;
  SectionPos: integer;
begin
  Result := Subset(Spec, csHitKeys);
  if not (Spec is TJSONObject) then Exit;
  Sections := MemberOf(Spec, 'sections');
  if Sections is TJSONObject then
  begin
    Parts := TJSONObject.Create;
    for SectionPos := 0 to Sections.Count - 1 do
      Parts.Add(TJSONObject(Sections).Names[SectionPos], Subset(Sections.Items[SectionPos], csHitPartKeys));
    TJSONObject(Result).Add('sections', Parts);
  end
  else if Sections <> nil then TJSONObject(Result).Add('sections', Sections.Clone);
end;

{ The track's volume (dB) when it is one number for the whole track (written or 0, no section
  changing it), so that its sound is its sound at 0 dB times one gain; False otherwise. }
function SynthPlainVolume(Spec: TJSONData; out VolumeDb: Double): boolean;
var
  Volume, Sections: TJSONData;
  SectionPos: integer;
begin
  Result := False;
  VolumeDb := 0;
  if not (Spec is TJSONObject) then Exit;
  Volume := TJSONObject(Spec).Find('volume');
  if Volume <> nil then
  begin
    if (Volume.JSONType <> jtNumber) or IsNan(Volume.AsFloat) or IsInfinite(Volume.AsFloat) then Exit;
    VolumeDb := Volume.AsFloat;
  end;
  Sections := MemberOf(Spec, 'sections');
  if (Sections <> nil) and not (Sections is TJSONObject) then Exit;
  if Sections <> nil then
    for SectionPos := 0 to Sections.Count - 1 do
      if not (Sections.Items[SectionPos] is TJSONObject) or
        (TJSONObject(Sections.Items[SectionPos]).Find('volume') <> nil) then Exit;
  Result := True;
end;

function Digest(Doc: TJSONData): string;
begin
  Result := Copy(LowerCase(SHA1Print(SHA1String(SynthCompactJSONText(Doc)))), 1, 24);
end;

function SynthTrackKeys(Data: TJSONData; const Score: TSynthScore; const Stamp: string): TSynthTrackKeys;
var
  Shared, Doc, DuckTo: TJSONObject;
  Tracks, Spec, Track: TJSONData;
  Ducks: TStringList;
  TrackPos, PartPos, MemberPos: integer;
  Name: string;
begin
  Result := nil;
  SetLength(Result, Length(Score.Tracks));
  Shared := TJSONObject.Create;
  Ducks := TStringList.Create;
  try
    Ducks.Sorted := True;
    Ducks.Duplicates := dupIgnore;
    if Data is TJSONObject then
      for MemberPos := 0 to Data.Count - 1 do
      begin
        Name := TJSONObject(Data).Names[MemberPos];
        if not IsOneOf(Name, csNotTrackInputs) then Shared.Add(Name, Data.Items[MemberPos].Clone);
      end;
    Tracks := MemberOf(Data, 'tracks');
    for TrackPos := 0 to High(Score.Tracks) do
    begin
      Ducks.Clear;
      for PartPos := 0 to High(Score.Tracks[TrackPos].Parts) do
        with Score.Tracks[TrackPos].Parts[PartPos].Duck do
          if IsOn and (Target <> 'beat') then Ducks.Add(Target);
      Spec := MemberOf(Tracks, Score.Tracks[TrackPos].Name);
      DuckTo := TJSONObject.Create;
      for Name in Ducks do DuckTo.Add(Name, HitInputs(MemberOf(Tracks, Name)));
      if Spec = nil then Track := TJSONNull.Create else Track := Spec.Clone;
      Doc := TJSONObject.Create(['song', Shared.Clone, 'name', Score.Tracks[TrackPos].Name, 'track', Track,
        'duck_to', DuckTo, 'stems', csSynthStemRenderVersion, 'build', Stamp]);
      try
        Result[TrackPos].Key := Digest(Doc);
        Result[TrackPos].LevelKey := '';
        if SynthPlainVolume(Spec, Result[TrackPos].VolumeDb) then
        begin
          if Track is TJSONObject then TJSONObject(Track).Delete('volume');
          Result[TrackPos].LevelKey := Digest(Doc);
        end;
      finally
        Doc.Free;
      end;
    end;
  finally
    Ducks.Free;
    Shared.Free;
  end;
end;

function SynthStemBytes(const Score: TSynthScore): Int64;
var
  SampleCount: Int64;
begin
  SampleCount := SynthScoreSamples(Score);
  if not Score.Loop then
    SampleCount := SampleCount + SynthSampleCount(csSynthBeforeSeconds) + SynthSampleCount(csSynthTailSeconds);
  Result := SampleCount * 2 * SizeOf(Double);
end;

function SynthKeptStemBytes(const Kept: TSynthKeptStem): Int64;
var
  ChannelPos: integer;
begin
  Result := Length(Kept.Power) * SizeOf(Double);
  for ChannelPos := 0 to High(Kept.Stem.Channels) do
    Result := Result + Int64(Length(Kept.Stem.Channels[ChannelPos])) * SizeOf(Double);
end;

function SynthStemFramePower(const Stem: TSynthTrackStem): TSynthSignal;
var
  Hop, SampleCount, FirstPos, EndPos: Int64;
  FramePos, SamplePos, ChannelPos: integer;
  Sum: Double;
begin
  Result := nil;
  Hop := Trunc(csSynthMeterSeconds * csSynthRate);
  SampleCount := Length(Stem.Channels[0]) - Stem.Before;
  if SampleCount <= 0 then Exit;
  SetLength(Result, (SampleCount + Hop - 1) div Hop);
  for FramePos := 0 to High(Result) do
  begin
    FirstPos := Stem.Before + FramePos * Hop;
    EndPos := Min(FirstPos + Hop, Int64(Length(Stem.Channels[0])));
    Sum := 0;
    for ChannelPos := 0 to 1 do
      for SamplePos := FirstPos to EndPos - 1 do
        Sum := Sum + Sqr(Stem.Channels[ChannelPos][SamplePos]);
    Result[FramePos] := Sum / (2 * (EndPos - FirstPos));
  end;
end;

function SynthKeptStemOf(const Stem: TSynthTrackStem; const Key: TSynthTrackKey): TSynthKeptStem;
begin
  Result := Default(TSynthKeptStem);
  Result.Stem := Stem;
  Result.Power := SynthStemFramePower(Stem);
  Result.LevelKey := Key.LevelKey;
  Result.VolumeDb := Key.VolumeDb;
end;

function SynthKeptStemAtVolume(const Kept: TSynthKeptStem; const Key: TSynthTrackKey): TSynthKeptStem;
var
  Gain: Double;
  ChannelPos, SamplePos: integer;
begin
  Gain := Power(10, (Key.VolumeDb - Kept.VolumeDb) / 20);
  Result := Default(TSynthKeptStem);
  Result.Stem.Name := Kept.Stem.Name;
  Result.Stem.Before := Kept.Stem.Before;
  Result.Stem.Offset := Kept.Stem.Offset;
  Result.Stem.Skipped := Kept.Stem.Skipped;
  SetLength(Result.Stem.Channels, Length(Kept.Stem.Channels));
  for ChannelPos := 0 to High(Kept.Stem.Channels) do
  begin
    SetLength(Result.Stem.Channels[ChannelPos], Length(Kept.Stem.Channels[ChannelPos]));
    for SamplePos := 0 to High(Kept.Stem.Channels[ChannelPos]) do
      Result.Stem.Channels[ChannelPos][SamplePos] := Kept.Stem.Channels[ChannelPos][SamplePos] * Gain;
  end;
  SetLength(Result.Power, Length(Kept.Power));
  for SamplePos := 0 to High(Kept.Power) do Result.Power[SamplePos] := Kept.Power[SamplePos] * Sqr(Gain);
  Result.LevelKey := Key.LevelKey;
  Result.VolumeDb := Key.VolumeDb;
  Result.IsScaled := True;
end;

function SynthMeterLevels(const Power: TSynthSignal; FrameCount: integer; Gain: Double): TSynthSignal;
var
  FramePos: integer;
  Db: Double;
begin
  Result := nil;
  SetLength(Result, FrameCount);
  for FramePos := 0 to FrameCount - 1 do
  begin
    if (FramePos < Length(Power)) and (Power[FramePos] > 0) and (Gain > 0) then
      Db := Max(10 * Log10(Power[FramePos]) + 20 * Log10(Gain), csSynthMeterFloorDb)
    else Db := csSynthMeterFloorDb;
    Result[FramePos] := Round(Db * 10) / 10;
  end;
end;

{ TSynthScoreStems }

constructor TSynthScoreStems.Create(ACache: TSynthStemCache; const AScore: TSynthScore;
  const AKeys: TSynthTrackKeys);
var
  TrackPos: integer;
begin
  inherited Create;
  FCache := ACache;
  FScore := AScore;
  FKeys := AKeys;
  SetLength(Powers, Length(FKeys));
  FKeepKeys := nil;
  // stems.py streamed: when the score's stems do not fit together, none is held back from going.
  if Length(FKeys) * SynthStemBytes(FScore) <= FCache.Budget then
  begin
    SetLength(FKeepKeys, Length(FKeys));
    for TrackPos := 0 to High(FKeys) do FKeepKeys[TrackPos] := FKeys[TrackPos].Key;
  end;
end;

function TSynthScoreStems.KeptStem(TrackPos: integer; out Stem: TSynthTrackStem): boolean;
var
  Kept: TSynthKeptStem;
begin
  Result := FCache.Find(FKeys[TrackPos].Key, Kept);
  if not Result and FCache.FindAtLevel(FKeys[TrackPos].LevelKey, Kept) then
  begin
    // Only the track's volume changed: its kept stem at the new volume.
    Kept := SynthKeptStemAtVolume(Kept, FKeys[TrackPos]);
    FCache.Put(FKeys[TrackPos].Key, Kept, FKeepKeys);
    ScaledNames := Concat(ScaledNames, [FScore.Tracks[TrackPos].Name]);
    Result := True;
  end;
  if not Result then Exit;
  Stem := Kept.Stem;
  Powers[TrackPos] := Kept.Power;
end;

procedure TSynthScoreStems.StemRendered(TrackPos: integer; const Stem: TSynthTrackStem);
var
  Kept: TSynthKeptStem;
begin
  Kept := SynthKeptStemOf(Stem, FKeys[TrackPos]);
  FCache.Put(FKeys[TrackPos].Key, Kept, FKeepKeys);
  Powers[TrackPos] := Kept.Power;
  RenderedNames := Concat(RenderedNames, [Stem.Name]);
end;

procedure TSynthScoreStems.MakeRoomForMissing;
var
  TrackPos, MissingCount: integer;
  Kept: TSynthKeptStem;
begin
  MissingCount := 0;
  for TrackPos := 0 to High(FKeys) do
    if not FCache.Find(FKeys[TrackPos].Key, Kept) then Inc(MissingCount);
  FCache.MakeRoom(MissingCount * SynthStemBytes(FScore), FKeepKeys);
end;

{ TSynthStemCache }

type
  // Coded by Claude (AI).
  TKeptStemItem = class
    Kept: TSynthKeptStem;
  end;

constructor TSynthStemCache.Create(ABudget: Int64);
begin
  inherited Create;
  FBudget := ABudget;
  FLock := TCriticalSection.Create;
  FKeys := TStringList.Create;
  FKeys.OwnsObjects := True;
  FLevels := TStringList.Create;
end;

destructor TSynthStemCache.Destroy;
begin
  FKeys.Free;
  FLevels.Free;
  FLock.Free;
  inherited Destroy;
end;

function TSynthStemCache.Find(const Key: string; out Kept: TSynthKeptStem): boolean;
var
  KeyPos: integer;
begin
  Kept := Default(TSynthKeptStem);
  FLock.Enter;
  try
    KeyPos := FKeys.IndexOf(Key);
    Result := KeyPos >= 0;
    if not Result then Exit;
    Kept := TKeptStemItem(FKeys.Objects[KeyPos]).Kept;
    FKeys.Move(KeyPos, FKeys.Count - 1);
  finally
    FLock.Leave;
  end;
end;

function TSynthStemCache.FindAtLevel(const LevelKey: string; out Kept: TSynthKeptStem): boolean;
var
  KeyPos: integer;
begin
  Kept := Default(TSynthKeptStem);
  Result := False;
  if LevelKey = '' then Exit;
  FLock.Enter;
  try
    if FLevels.IndexOfName(LevelKey) < 0 then Exit;
    KeyPos := FKeys.IndexOf(FLevels.Values[LevelKey]);
    Result := KeyPos >= 0;
    if Result then Kept := TKeptStemItem(FKeys.Objects[KeyPos]).Kept;
  finally
    FLock.Leave;
  end;
end;

procedure TSynthStemCache.TrimTo(Limit: Int64; const KeepKeys: TStringArray);
var
  Total: Int64;
  KeyPos, LevelPos: integer;
begin
  Total := 0;
  for KeyPos := 0 to FKeys.Count - 1 do Inc(Total, SynthKeptStemBytes(TKeptStemItem(FKeys.Objects[KeyPos]).Kept));
  KeyPos := 0;
  while (Total > Limit) and (KeyPos < FKeys.Count) do
  begin
    if IsOneOf(FKeys[KeyPos], KeepKeys) then
    begin
      Inc(KeyPos);
      Continue;
    end;
    Dec(Total, SynthKeptStemBytes(TKeptStemItem(FKeys.Objects[KeyPos]).Kept));
    for LevelPos := FLevels.Count - 1 downto 0 do
      if FLevels.ValueFromIndex[LevelPos] = FKeys[KeyPos] then FLevels.Delete(LevelPos);
    FKeys.Delete(KeyPos);
  end;
end;

procedure TSynthStemCache.Put(const Key: string; const Kept: TSynthKeptStem; const KeepKeys: TStringArray);
var
  Item: TKeptStemItem;
  KeyPos: integer;
begin
  FLock.Enter;
  try
    KeyPos := FKeys.IndexOf(Key);
    if KeyPos >= 0 then FKeys.Delete(KeyPos);
    Item := TKeptStemItem.Create;
    Item.Kept := Kept;
    FKeys.AddObject(Key, Item);
    if (Kept.LevelKey <> '') and not Kept.IsScaled then FLevels.Values[Kept.LevelKey] := Key;
    TrimTo(FBudget, Concat(KeepKeys, [Key]));
  finally
    FLock.Leave;
  end;
end;

procedure TSynthStemCache.MakeRoom(Bytes: Int64; const KeepKeys: TStringArray);
begin
  FLock.Enter;
  try
    TrimTo(Max(FBudget - Bytes, Int64(0)), KeepKeys);
  finally
    FLock.Leave;
  end;
end;

function TSynthStemCache.HeldBytes: Int64;
var
  KeyPos: integer;
begin
  Result := 0;
  FLock.Enter;
  try
    for KeyPos := 0 to FKeys.Count - 1 do Inc(Result, SynthKeptStemBytes(TKeptStemItem(FKeys.Objects[KeyPos]).Kept));
  finally
    FLock.Leave;
  end;
end;

end.
