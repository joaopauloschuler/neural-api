(*
Synth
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

// Synth: music from a JSON score file and named sound effects, as 16-bit WAV
// files at 48 kHz, made on this computer without any model. Commands: render,
// check (also of a WAV file, --compare, --png), sound, instruments, effects, sounds, templates, template, outline,
// edit, propose. With --json every
// command answers one JSON object on stdout; problems come as
// [{place, sentence}] and the exit code is not 0. README.md beside this file
// lists the commands; SCORE-FORMAT.md is the score format, COOKBOOK.md examples.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
program Synth;

{$mode objfpc}{$H+}

uses
  {$IFDEF UNIX}cthreads,{$ENDIF}
  Classes, SysUtils, StrUtils, Math, fpjson, jsonparser,
  neuralthread, neuralsynthdsp, neuralsynththeory, neuralsynthinstruments, neuralsynthscore,
  neuralsynthrender, neuralsynthsounds, neuralsynthcheck, neuralsynthcatalogue, neuralsynthedit, neuralsynthagent,
  neuralsynthpicture;

const
  csExitProblems = 1;
  csExitCommandLine = 2;
  csMaxThreads = 1024;
  csValueFlags: array[0..14] of string = ('--out', '--bars', '--threads', '--seed', '--duration', '--pitch',
    '--intensity', '--templates', '--templates-dir', '--ops', '--reply', '--agent', '--base', '--compare', '--png');
  csCommands: array[0..11] of string = ('render', 'check', 'sound', 'instruments', 'effects', 'sounds', 'templates',
    'template', 'outline', 'edit', 'propose', 'help');
  // The options each command takes (csCommands' order; --json takes every command).
  csCommandFlags: array[0..11] of string = ('--out --bars --threads --seed', '--out --bars --threads --seed --compare --png',
    '--out --duration --pitch --intensity --seed', '', '', '', '--templates-dir', '--out --force --templates-dir', '',
    '--ops --out --dry-run', '--reply --ops --agent --base --dry-run', '');

type
  { A problem the program reports: Place (a flag, a setting, "score", "file") and the sentence. }
  // Coded by Claude (AI).
  ESynthCommandProblem = class(Exception)
  public
    Place: string;
    ExitCode: integer;
    constructor CreatePlace(const APlace, ASentence: string; AExitCode: integer = csExitProblems);
  end;

  { What check measures: a score (with its options and, once checked, its render) or an audio file's samples. }
  // Coded by Claude (AI).
  TSynthCheckPiece = record
    FileName: string;
    IsAudio: boolean;
    Score: TSynthScore;
    Options: TSynthRenderOptions;
    Samples: TSynthChannels;
    Seconds: Double;
    Render: TSynthRender;
    Report: TSynthCheckReport;
  end;

  { One run of the program: the command line read, the JSON answer being built, the progress shown. }
  // Coded by Claude (AI).
  TSynthCommandRunner = class
  private
    FCommand: string;
    FPositional: TStringArray;
    FValues: TStringList;
    FIsJson, FIsForce, FIsDryRun: boolean;
    FAnswer: TJSONObject;
    FNextProgressTick: QWord;
    function HasValue(const Flag: string): boolean;
    function ValueOf(const Flag: string): string;
    // The flag's value as a number in Low..High (Whole: a whole number); Default when absent.
    function NumberOf(const Flag: string; Default, Low, High: Double; IsWhole: boolean): Double;
    function TemplateDir: string;
    // Writes Text to stdout unless the answer is JSON.
    procedure Say(const Text: string);
    // Refuses a file that exists unless --force.
    procedure CheckOutFile(const FileName: string);
    // Refuses an option the command does not take.
    procedure CheckCommandFlags;
    function OnRenderProgress(const Progress: TSynthRenderProgress): boolean;
    // The score of render and check (one file), its --seed, --bars and --threads; BarsLabel '' for the whole.
    procedure ReadScoreOptions(const Command: string; out ScoreFile: string; out Score: TSynthScore;
      out Options: TSynthRenderOptions; out BarsLabel: string);
    procedure RunRender;
    // A piece to check (cli.py _music_check's load): a score with its options, or an audio file at 48 kHz.
    procedure LoadCheckPiece(const FileName: string; out Piece: TSynthCheckPiece);
    procedure CheckPiece(var Piece: TSynthCheckPiece; Hop: integer);
    procedure RunCheck;
    procedure RunSound;
    procedure RunInstruments;
    procedure RunEffects;
    procedure RunSounds;
    procedure RunTemplates;
    procedure RunTemplate;
    procedure RunOutline;
    procedure RunEdit;
    // agent.agent_propose: a reply (or operations) checked and written into a studio session's inbox/.
    procedure RunPropose;
  public
    constructor Create;
    destructor Destroy; override;
    // Reads ParamStr(1..); raises ESynthCommandProblem for a wrong command line.
    procedure ReadCommandLine;
    // Runs the command; returns the exit code (0: done).
    function Run: integer;
  end;

constructor ESynthCommandProblem.CreatePlace(const APlace, ASentence: string; AExitCode: integer);
begin
  inherited Create(ASentence);
  Place := APlace;
  ExitCode := AExitCode;
end;

procedure PrintUsage;
begin
  WriteLn('Synth: music from a JSON score file and sound effects by name, as 16-bit WAV at 48 kHz.');
  WriteLn;
  WriteLn('  Synth render SCORE.json [--out FILE.wav] [--bars 33-48|33|SECTION] [--threads N] [--seed N]');
  WriteLn('  Synth check SCORE.json|FILE.wav [--compare OTHER] [--png FILE.png] [--out FILE.wav] [--bars ...]');
  WriteLn('                                [--threads N] [--seed N]   how the piece will sit under narration, in');
  WriteLn('                                words and numbers, with advice (one render); a WAV file is checked as');
  WriteLn('                                it is; --compare: a second piece side by side; --png: the spectrogram');
  WriteLn('  Synth sound NAME [--duration SECONDS] [--pitch SEMITONES] [--intensity 0..1] [--seed N] [--out FILE.wav]');
  WriteLn('  Synth instruments [NAME]      every instrument with its settings (or one)');
  WriteLn('  Synth effects                 the track effects with their fields');
  WriteLn('  Synth sounds                  the sound effects with their settings');
  WriteLn('  Synth templates               the score templates');
  WriteLn('  Synth template NAME [--out FILE.json] [--force]   a template''s score (stdout without --out)');
  WriteLn('  Synth outline SCORE.json      sections, chords as Roman numerals, tracks and their steps');
  WriteLn('  Synth edit SCORE.json --ops JSON [--out FILE.json] [--dry-run]   change a score by operations');
  WriteLn('                                (one object or a list: set, delete, insert, rename, unset, add_track,');
  WriteLn('                                delete_track, add_section, remove_section, rename_section,');
  WriteLn('                                change_instrument, play_mode, section_plays; README.md lists them)');
  WriteLn('  Synth propose SESSION_FOLDER (--reply FILE | --ops JSON) [--agent NAME] [--base N] [--dry-run]');
  WriteLn('                                an assistant''s answer to the studio''s "Ask an agent" as a proposal:');
  WriteLn('                                checked, then put in the session''s inbox/, which the web UI picks up');
  WriteLn;
  WriteLn('Every command takes --json: one JSON object on stdout, {"ok": true, ...} or');
  WriteLn('{"ok": false, "problems": [{"place", "sentence"}]} with exit code 1 (2: a wrong command line).');
  WriteLn('--threads: tracks rendered at once (default: this computer''s processors).');
  WriteLn('--force: template --out overwrites a file that exists. render, check and sound overwrite their --out.');
  WriteLn('edit writes the score file itself unless --out; --dry-run writes nothing and shows the result.');
  WriteLn('--templates-dir DIR: the template folder (default: examples/Synth/templates found below the current');
  WriteLn('folder or the program''s folder). The score format: examples/Synth/SCORE-FORMAT.md.');
end;

{ TSynthCommandRunner }

constructor TSynthCommandRunner.Create;
begin
  inherited Create;
  FValues := TStringList.Create;
  FAnswer := TJSONObject.Create;
end;

destructor TSynthCommandRunner.Destroy;
begin
  FAnswer.Free;
  FValues.Free;
  inherited Destroy;
end;

procedure TSynthCommandRunner.ReadCommandLine;
var
  ArgPos: integer;
  Arg, Flag, Value: string;
  EqualPos: integer;
begin
  FPositional := nil;
  // --json holds wherever it stands, also when an earlier argument is refused.
  for ArgPos := 1 to ParamCount do
    if ParamStr(ArgPos) = '--json' then FIsJson := True;
  ArgPos := 1;
  while ArgPos <= ParamCount do
  begin
    Arg := ParamStr(ArgPos);
    Inc(ArgPos);
    if Arg = '--json' then FIsJson := True
    else if Arg = '--force' then FIsForce := True
    else if Arg = '--dry-run' then FIsDryRun := True
    else if (Arg = '--help') or (Arg = '-h') then FCommand := 'help'
    else if Copy(Arg, 1, 2) = '--' then
    begin
      Flag := Arg;
      Value := '';
      EqualPos := Pos('=', Arg);
      if EqualPos > 0 then
      begin
        Flag := Copy(Arg, 1, EqualPos - 1);
        Value := Copy(Arg, EqualPos + 1, MaxInt);
      end;
      if not AnsiMatchStr(Flag, csValueFlags) then
        raise ESynthCommandProblem.CreatePlace(Flag, 'unknown option' + SynthDidYouMean(Flag, csValueFlags) +
          ' (Synth help lists the options)', csExitCommandLine);
      if EqualPos = 0 then
      begin
        // A value never starts with "--" (a negative number has one "-"): that is the next option.
        if (ArgPos > ParamCount) or (Copy(ParamStr(ArgPos), 1, 2) = '--') then
          raise ESynthCommandProblem.CreatePlace(Flag, 'needs a value: ' + Flag + ' VALUE', csExitCommandLine);
        Value := ParamStr(ArgPos);
        Inc(ArgPos);
      end;
      if Flag = '--templates' then Flag := '--templates-dir';
      FValues.Values[Flag] := Value;
      if Value = '' then FValues.Add(Flag + '=');
    end
    else if FCommand = '' then FCommand := Arg
    else
    begin
      SetLength(FPositional, Length(FPositional) + 1);
      FPositional[High(FPositional)] := Arg;
    end;
  end;
  if FCommand = '' then FCommand := 'help';
  if not AnsiMatchStr(FCommand, csCommands) then
    raise ESynthCommandProblem.CreatePlace('command', 'unknown command ' + SynthQuoted(FCommand) +
      SynthDidYouMean(FCommand, csCommands) + ' (commands: ' + SynthJoinNames(csCommands) + ')', csExitCommandLine);
  CheckCommandFlags;
end;

procedure TSynthCommandRunner.CheckCommandFlags;
var
  Allowed, AllowedText, Flag: string;
  FlagPos: integer;
begin
  Allowed := csCommandFlags[AnsiIndexStr(FCommand, csCommands)];
  if Allowed = '' then AllowedText := 'none but --json'
  else AllowedText := StringReplace(Allowed, ' ', ', ', [rfReplaceAll]) + ', --json';
  for FlagPos := -2 to FValues.Count - 1 do
  begin
    if FlagPos = -2 then
    begin
      if not FIsForce then Continue;
      Flag := '--force';
    end
    else if FlagPos = -1 then
    begin
      if not FIsDryRun then Continue;
      Flag := '--dry-run';
    end
    else Flag := FValues.Names[FlagPos];
    if Pos(' ' + Flag + ' ', ' ' + Allowed + ' ') = 0 then
      raise ESynthCommandProblem.CreatePlace(Flag, FCommand + ' does not take ' + Flag + ' (its options: ' +
        AllowedText + ')', csExitCommandLine);
  end;
end;
function TSynthCommandRunner.HasValue(const Flag: string): boolean;
begin
  Result := FValues.IndexOfName(Flag) >= 0;
end;

function TSynthCommandRunner.ValueOf(const Flag: string): string;
begin
  Result := FValues.Values[Flag];
end;

function TSynthCommandRunner.NumberOf(const Flag: string; Default, Low, High: Double; IsWhole: boolean): Double;
var
  Kind: string;
begin
  if not HasValue(Flag) then Exit(Default);
  if IsWhole then Kind := 'a whole number' else Kind := 'a number';
  if not IsInfinite(Low) then Kind := Kind + ' from ' + SynthNumberText(Low) + ' to ' + SynthNumberText(High);
  if not SynthReadNumber(ValueOf(Flag), Result) or IsInfinite(Result) or (IsWhole and (Frac(Result) <> 0)) or
    (Result < Low) or (Result > High) then
    raise ESynthCommandProblem.CreatePlace(Flag, 'expected ' + Kind + ', got ' + SynthQuoted(ValueOf(Flag)),
      csExitCommandLine);
end;

function TSynthCommandRunner.TemplateDir: string;
begin
  if HasValue('--templates-dir') then
  begin
    Result := ExpandFileName(ValueOf('--templates-dir'));
    if not DirectoryExists(Result) then
      raise ESynthCommandProblem.CreatePlace('--templates-dir', 'there is no folder ' + SynthQuoted(Result),
        csExitCommandLine);
  end
  else
  begin
    Result := SynthFindTemplateDir;
    if Result = '' then
      raise ESynthCommandProblem.CreatePlace('--templates-dir', SynthTemplateDirMissingText +
        '; give the folder with --templates-dir DIR');
  end;
end;

procedure TSynthCommandRunner.Say(const Text: string);
begin
  if not FIsJson then WriteLn(Text);
end;

procedure TSynthCommandRunner.CheckOutFile(const FileName: string);
begin
  if FileExists(FileName) and not FIsForce and (FCommand = 'template') then
    raise ESynthCommandProblem.CreatePlace('--out', 'the file ' + SynthQuoted(FileName) +
      ' exists; give --force to overwrite it');
end;

function TSynthCommandRunner.OnRenderProgress(const Progress: TSynthRenderProgress): boolean;
var
  Tick: QWord;
begin
  Result := True;
  if FIsJson then Exit;
  Tick := GetTickCount64;
  if Tick < FNextProgressTick then Exit;
  FNextProgressTick := Tick + 1000;
  if Progress.IsChecking then
    WriteLn(StdErr, Format('checking the piece, %d%%', [Round(100 * Progress.Fraction)]))
  else if Progress.TrackPos < Progress.TrackCount then
    WriteLn(StdErr, Format('track %d of %d (%s), %d%% of the piece', [Progress.TrackPos + 1, Progress.TrackCount,
      Progress.TrackName, Round(100 * Progress.Fraction)]))
  else
    WriteLn(StdErr, Format('finishing the piece, %d%%', [Round(100 * Progress.Fraction)]));
end;

function DecibelText(Value: Double): string;
begin
  if IsInfinite(Value) or IsNan(Value) then Result := '-inf'
  else Result := FormatFloat('0.0', Value, SynthFormatSettings);
end;

function DecibelsOf(Linear: Double): Double;
begin
  if Linear <= 0 then Result := NegInfinity else Result := 20 * Log10(Linear);
end;

procedure TSynthCommandRunner.ReadScoreOptions(const Command: string; out ScoreFile: string; out Score: TSynthScore;
  out Options: TSynthRenderOptions; out BarsLabel: string);
begin
  if Length(FPositional) <> 1 then
    raise ESynthCommandProblem.CreatePlace('command', Command + ' takes one score file: Synth ' + Command + ' SCORE.json',
      csExitCommandLine);
  ScoreFile := FPositional[0];
  Options := SynthDefaultRenderOptions;
  Options.ThreadCount := Round(NumberOf('--threads', NeuralDefaultThreadCount, 1, csMaxThreads, True));
  Score := SynthLoadScore(ScoreFile);
  Score.Seed := Round(NumberOf('--seed', Score.Seed, 0, 2147483647, True));
  BarsLabel := '';
  if HasValue('--bars') then
  begin
    try
      Options.Bars := SynthParseBarRange(ValueOf('--bars'), Score);
    except
      on E: ESynthRenderRefused do raise ESynthCommandProblem.CreatePlace('--bars', E.Message);
    end;
    Options.HasBars := True;
    BarsLabel := IntToStr(Options.Bars.FirstBar + 1) + '-' + IntToStr(Options.Bars.EndBar);
  end;
  Options.OnProgress := @OnRenderProgress;
end;

procedure TSynthCommandRunner.RunRender;
var
  ScoreFile, OutFile, BarsLabel: string;
  Score: TSynthScore;
  Options: TSynthRenderOptions;
  Render: TSynthRender;
  StartTick: QWord;
  RenderSeconds, Seconds: Double;
  Warnings: TJSONArray;
  WarningPos: integer;
begin
  ReadScoreOptions('render', ScoreFile, Score, Options, BarsLabel);
  if HasValue('--out') then OutFile := ValueOf('--out')
  else if BarsLabel <> '' then OutFile := ChangeFileExt(ExtractFileName(ScoreFile), '') + '-bars' + BarsLabel + '.wav'
  else OutFile := ChangeFileExt(ExtractFileName(ScoreFile), '') + '.wav';
  StartTick := GetTickCount64;
  try
    Render := SynthRenderScore(Score, Options);
  except
    on E: ESynthRenderRefused do raise ESynthCommandProblem.CreatePlace('score', E.Message);
  end;
  RenderSeconds := (GetTickCount64 - StartTick) / 1000;
  SynthWriteRenderWav(OutFile, Render);
  Seconds := Length(Render.Channels[0]) / csSynthRate;
  FAnswer.Add('score', ScoreFile);
  FAnswer.Add('title', Score.Title);
  FAnswer.Add('file', OutFile);
  FAnswer.Add('seconds', SynthNumberJSON(RoundTo(Seconds, -3)));
  FAnswer.Add('samples', Length(Render.Channels[0]));
  FAnswer.Add('channels', Length(Render.Channels));
  FAnswer.Add('sample_rate', csSynthRate);
  FAnswer.Add('loop', Score.Loop and not Options.HasBars);
  if BarsLabel <> '' then FAnswer.Add('bars', BarsLabel) else FAnswer.Add('bars', TJSONNull.Create);
  FAnswer.Add('seed', Score.Seed);
  FAnswer.Add('loudness_lufs', SynthNumberJSON(RoundTo(Render.Loudness, -2)));
  FAnswer.Add('peak_dbfs', SynthNumberJSON(RoundTo(DecibelsOf(Render.Peak), -2)));
  FAnswer.Add('threads', Options.ThreadCount);
  FAnswer.Add('render_seconds', SynthNumberJSON(RoundTo(RenderSeconds, -2)));
  Warnings := TJSONArray.Create;
  for WarningPos := 0 to High(Render.Warnings) do Warnings.Add(Render.Warnings[WarningPos]);
  FAnswer.Add('warnings', Warnings);
  Say(Format('Wrote %s: %s s, %d channels, 48 kHz; loudness %s LUFS, peak %s dBFS; made in %s s on %d threads.',
    [OutFile, FormatFloat('0.0', Seconds, SynthFormatSettings), Length(Render.Channels),
    DecibelText(Render.Loudness), DecibelText(DecibelsOf(Render.Peak)),
    FormatFloat('0.0', RenderSeconds, SynthFormatSettings), Options.ThreadCount]));
  for WarningPos := 0 to High(Render.Warnings) do Say('Warning: ' + Render.Warnings[WarningPos]);
end;

// A score's file name (.json or no extension); any other file is read as audio (check.py: not .yaml).
function IsScoreFileName(const FileName: string): boolean;
begin
  Result := (ExtractFileExt(FileName) = '') or SameText(ExtractFileExt(FileName), '.json');
end;

procedure TSynthCommandRunner.LoadCheckPiece(const FileName: string; out Piece: TSynthCheckPiece);
var
  SampleRate, ChannelPos: integer;
begin
  Piece := Default(TSynthCheckPiece);
  Piece.FileName := FileName;
  Piece.IsAudio := not IsScoreFileName(FileName);
  if not Piece.IsAudio then
  begin
    Piece.Score := SynthLoadScore(FileName);
    Piece.Score.Seed := Round(NumberOf('--seed', Piece.Score.Seed, 0, 2147483647, True));
    Piece.Options := SynthDefaultRenderOptions;
    Piece.Options.ThreadCount := Round(NumberOf('--threads', NeuralDefaultThreadCount, 1, csMaxThreads, True));
    Piece.Options.OnProgress := @OnRenderProgress;
    if HasValue('--bars') then
    begin
      try
        Piece.Options.Bars := SynthParseBarRange(ValueOf('--bars'), Piece.Score);
      except
        on E: ESynthRenderRefused do raise ESynthCommandProblem.CreatePlace('--bars', E.Message);
      end;
      Piece.Options.HasBars := True;
      Piece.Seconds := SynthScoreSamples(SynthExcerptScore(Piece.Score, Piece.Options.Bars)) / csSynthRate;
    end
    else Piece.Seconds := SynthScoreSamples(Piece.Score) / csSynthRate;
    Exit;
  end;
  if HasValue('--bars') then
    raise ESynthCommandProblem.CreatePlace('--bars', '--bars checks some bars of a score file; ' + FileName +
      ' is an audio file');
  if not FileExists(FileName) then
    raise ESynthCommandProblem.CreatePlace('file', 'file not found: ' + FileName + ' (looked for ' +
      ExpandFileName(FileName) + ')');
  try
    Piece.Samples := SynthReadWav(FileName, SampleRate, 32768, 2);
  except
    on E: ESynthWavUnreadable do
      raise ESynthCommandProblem.CreatePlace('file', 'cannot read sound file ' + FileName + ': ' + E.Message);
    on E: EStreamError do
      raise ESynthCommandProblem.CreatePlace('file', 'cannot read sound file ' + FileName + ': ' + E.Message);
  end;
  if Length(Piece.Samples[0]) * Int64(csSynthRate) div SampleRate > High(integer) then
    raise ESynthCommandProblem.CreatePlace('file', Format('cannot read sound file %s: at 48 kHz it would have more ' +
      'than %d samples per channel, more than this program counts', [FileName, High(integer)]));
  // As the original decodes it: at 48 kHz.
  if SampleRate <> csSynthRate then
    for ChannelPos := 0 to High(Piece.Samples) do
      Piece.Samples[ChannelPos] := SynthResample(Piece.Samples[ChannelPos], SampleRate, csSynthRate);
  Piece.Seconds := Length(Piece.Samples[0]) / csSynthRate;
end;

procedure TSynthCommandRunner.CheckPiece(var Piece: TSynthCheckPiece; Hop: integer);
begin
  if Piece.IsAudio then
    Piece.Report := SynthCheckAudio(Piece.Samples, ChangeFileExt(ExtractFileName(Piece.FileName), ''), Hop,
      Round(NumberOf('--threads', NeuralDefaultThreadCount, 1, csMaxThreads, True)), @OnRenderProgress)
  else
    try
      Piece.Report := SynthCheckScore(Piece.Score, Piece.Options, Hop, Piece.Render);
    except
      on E: ESynthRenderRefused do raise ESynthCommandProblem.CreatePlace('score', E.Message);
    end;
end;

procedure TSynthCommandRunner.RunCheck;
var
  Pieces: array of TSynthCheckPiece;
  PieceCount, PiecePos, MemberPos, WarningPos, Hop, ThreadCount: integer;
  PictureFile, OutFile: string;
  Reported, Other, Files, Compared: TJSONObject;
  Warnings: TJSONArray;
  Reports: array of TSynthCheckReport;
  StartTick: QWord;
  CheckSeconds: Double;
begin
  if Length(FPositional) <> 1 then
    raise ESynthCommandProblem.CreatePlace('command', 'check takes one score or WAV file: Synth check SCORE.json|FILE.wav ' +
      '[--compare OTHER.json|OTHER.wav]', csExitCommandLine);
  ThreadCount := Round(NumberOf('--threads', NeuralDefaultThreadCount, 1, csMaxThreads, True));
  PictureFile := '';
  if HasValue('--png') then
  begin
    PictureFile := ValueOf('--png');
    if not SameText(ExtractFileExt(PictureFile), '.png') then
      raise ESynthCommandProblem.CreatePlace('--png', '--png must be a .png file, got ' + PictureFile, csExitCommandLine);
  end;
  if HasValue('--compare') then PieceCount := 2 else PieceCount := 1;
  SetLength(Pieces, PieceCount);
  LoadCheckPiece(FPositional[0], Pieces[0]);
  if PieceCount = 2 then LoadCheckPiece(ValueOf('--compare'), Pieces[1]);
  if HasValue('--out') and Pieces[0].IsAudio then
    raise ESynthCommandProblem.CreatePlace('--out', '--out writes the audio a score renders to; ' + FPositional[0] +
      ' is an audio file');
  if HasValue('--seed') and Pieces[0].IsAudio and ((PieceCount = 1) or Pieces[1].IsAudio) then
    raise ESynthCommandProblem.CreatePlace('--seed', '--seed sets a score''s seed; ' + FPositional[0] + ' is an audio file');
  // One time scale for both (cli.py: the frame hop of the longer).
  Hop := SynthCheckFrameHop(Pieces[0].Seconds);
  if PieceCount = 2 then Hop := SynthCheckFrameHop(Max(Pieces[0].Seconds, Pieces[1].Seconds));
  StartTick := GetTickCount64;
  SetLength(Reports, PieceCount);
  for PiecePos := 0 to PieceCount - 1 do
  begin
    CheckPiece(Pieces[PiecePos], Hop);
    Reports[PiecePos] := Pieces[PiecePos].Report;
  end;
  CheckSeconds := (GetTickCount64 - StartTick) / 1000;
  OutFile := '';
  if HasValue('--out') then
  begin
    OutFile := ValueOf('--out');
    SynthWriteRenderWav(OutFile, Pieces[0].Render);
  end;
  if PictureFile <> '' then
    try
      SynthWriteCheckPicture(PictureFile, Reports);
    except
      on E: Exception do raise ESynthCommandProblem.CreatePlace('--png', 'the file cannot be written (' + E.Message + ')');
    end;
  with Pieces[0] do
  begin
    if IsAudio then FAnswer.Add('score', TJSONNull.Create) else FAnswer.Add('score', FileName);
    if IsAudio then FAnswer.Add('audio', FileName) else FAnswer.Add('audio', TJSONNull.Create);
    if Options.HasBars then
      FAnswer.Add('bars', IntToStr(Options.Bars.FirstBar + 1) + '-' + IntToStr(Options.Bars.EndBar))
    else FAnswer.Add('bars', TJSONNull.Create);
    if IsAudio then FAnswer.Add('seed', TJSONNull.Create) else FAnswer.Add('seed', Score.Seed);
  end;
  FAnswer.Add('threads', ThreadCount);
  if OutFile <> '' then FAnswer.Add('file', OutFile) else FAnswer.Add('file', TJSONNull.Create);
  Reported := SynthCheckJSON(Pieces[0].Report);
  Other := nil;
  try
    for MemberPos := 0 to Reported.Count - 1 do
      FAnswer.Add(Reported.Names[MemberPos], Reported.Items[MemberPos].Clone);
    Files := TJSONObject.Create;
    FAnswer.Add('files', Files);
    if PictureFile <> '' then Files.Add('spectrogram', PictureFile) else Files.Add('spectrogram', TJSONNull.Create);
    if PieceCount = 2 then
    begin
      Other := SynthCheckJSON(Pieces[1].Report);
      Compared := TJSONObject.Create(['file', Pieces[1].FileName]);
      FAnswer.Add('compare', Compared);
      Compared.Add('report', Other.Clone);
      Compared.Add('table', SynthCheckCompareJSON(Reported, Other));
    end
    else FAnswer.Add('compare', TJSONNull.Create);
    FAnswer.Add('check_seconds', SynthRoundedJSON(CheckSeconds, 2));
    Warnings := TJSONArray.Create;
    for WarningPos := 0 to High(Pieces[0].Render.Warnings) do Warnings.Add(Pieces[0].Render.Warnings[WarningPos]);
    FAnswer.Add('warnings', Warnings);
    Say(SynthCheckText(Pieces[0].Report));
    if PieceCount = 2 then
    begin
      Say('');
      Say('compared with ' + Pieces[1].FileName + ':');
      Say(SynthCheckCompareText(Reported, Other));
    end;
  finally
    Other.Free;
    Reported.Free;
  end;
  Say('');
  for WarningPos := 0 to High(Pieces[0].Render.Warnings) do Say('Warning: ' + Pieces[0].Render.Warnings[WarningPos]);
  if OutFile <> '' then Say('Wrote ' + OutFile + ' (the audio the check measured).');
  if PictureFile <> '' then Say('spectrogram: ' + PictureFile);
  if (PieceCount = 1) and not Pieces[0].IsAudio then
    Say(Format('Checked in %s s (one render, %s s) on %d threads.', [FormatFloat('0.0', Pieces[0].Report.TotalSeconds,
      SynthFormatSettings), FormatFloat('0.0', Pieces[0].Report.RenderSeconds, SynthFormatSettings), ThreadCount]))
  else
    Say(Format('Checked in %s s on %d threads.', [FormatFloat('0.0', CheckSeconds, SynthFormatSettings), ThreadCount]));
end;

procedure TSynthCommandRunner.RunSound;
var
  Name, OutFile, Place, Sentence: string;
  Sound: TSynthSound;
  Duration, Pitch, Intensity: Double;
  Seed: Int64;
  Fft: TSynthFFT;
  Channels: TSynthChannels;
  SamplePos: integer;
  Peak: Double;
begin
  if Length(FPositional) <> 1 then
    raise ESynthCommandProblem.CreatePlace('command', 'sound takes one sound name: Synth sound NAME (Synth sounds lists them)',
      csExitCommandLine);
  Name := FPositional[0];
  if SynthSoundIndex(Name) < 0 then
    raise ESynthCommandProblem.CreatePlace('sound', SynthUnknownSoundMessage(Name));
  Sound := SynthSoundNamed(Name);
  Duration := NumberOf('--duration', Sound.Duration, -Infinity, Infinity, False);
  Pitch := NumberOf('--pitch', csSynthSoundPitchDefault, -Infinity, Infinity, False);
  Intensity := NumberOf('--intensity', csSynthSoundIntensityDefault, -Infinity, Infinity, False);
  Seed := Round(NumberOf('--seed', csSynthSoundSeedDefault, -Infinity, Infinity, True));
  if SynthSoundProblem(Name, Duration, Pitch, Intensity, Seed, Place, Sentence) then
    raise ESynthCommandProblem.CreatePlace('--' + Place, Sentence);
  if HasValue('--out') then OutFile := ValueOf('--out') else OutFile := Name + '.wav';
  Fft := Default(TSynthFFT);
  try
    Channels := SynthRenderSound(Fft, Name, Duration, Pitch, Intensity, Seed);
  finally
    SynthFFTRelease(Fft);
  end;
  SynthWriteWavFile(OutFile, Channels);
  Peak := 0;
  for SamplePos := 0 to High(Channels[0]) do Peak := Max(Peak, Abs(Channels[0][SamplePos]));
  FAnswer.Add('sound', Name);
  FAnswer.Add('file', OutFile);
  FAnswer.Add('seconds', SynthNumberJSON(RoundTo(Length(Channels[0]) / csSynthRate, -3)));
  FAnswer.Add('samples', Length(Channels[0]));
  FAnswer.Add('channels', Length(Channels));
  FAnswer.Add('sample_rate', csSynthRate);
  FAnswer.Add('duration', SynthNumberJSON(Duration));
  FAnswer.Add('pitch', SynthNumberJSON(Pitch));
  FAnswer.Add('intensity', SynthNumberJSON(Intensity));
  FAnswer.Add('seed', Seed);
  FAnswer.Add('peak_dbfs', SynthNumberJSON(RoundTo(DecibelsOf(Peak), -2)));
  Say(Format('Wrote %s: %s, %s s (pitch %s, intensity %s, seed %d), one channel, 48 kHz; peak %s dBFS.',
    [OutFile, Name, SynthNumberText(Duration), SynthNumberText(Pitch), SynthNumberText(Intensity), Seed,
    DecibelText(DecibelsOf(Peak))]));
end;

procedure TSynthCommandRunner.RunInstruments;
var
  InstrumentPos, LinePos: integer;
  Instrument: TSynthInstrument;
  Lines: TStringArray;
  Kind: string;
begin
  if Length(FPositional) > 1 then
    raise ESynthCommandProblem.CreatePlace('command', 'instruments takes at most one instrument name', csExitCommandLine);
  if Length(FPositional) = 1 then
  begin
    Instrument := SynthFindInstrument(FPositional[0]);
    if Instrument = nil then
      raise ESynthCommandProblem.CreatePlace('instrument', 'unknown instrument ' + SynthQuoted(FPositional[0]) +
        SynthDidYouMean(FPositional[0], SynthInstrumentNames) + ' (instruments: ' +
        SynthJoinNames(SynthInstrumentNames) + ')');
    FAnswer.Add('instrument', SynthInstrumentJSON(Instrument));
  end
  else
    FAnswer.Add('instruments', SynthInstrumentsJSON);
  for InstrumentPos := 0 to SynthInstrumentCount - 1 do
  begin
    Instrument := SynthInstrumentAt(InstrumentPos);
    if (Length(FPositional) = 1) and (Instrument.Name <> FPositional[0]) then Continue;
    Kind := csSynthKindNames[Instrument.Kind] + ', ' + Instrument.Group;
    if Instrument.RangeLow <> '' then Kind := Kind + ', ' + Instrument.RangeLow + ' to ' + Instrument.RangeHigh;
    if Assigned(Instrument.SlurCheck) then Kind := Kind + ', can slur';
    Say(Instrument.Name + ' (' + Kind + '): ' + Instrument.Words);
    Lines := SynthSettingLines(Instrument);
    for LinePos := 0 to High(Lines) do Say(Lines[LinePos]);
  end;
end;

procedure TSynthCommandRunner.RunEffects;
var
  EffectPos, FieldPos: integer;
  Effect: TSynthEffect;
  Line: string;
begin
  FAnswer.Add('effects', SynthEffectsJSON);
  for EffectPos := 0 to SynthEffectCount - 1 do
  begin
    Effect := SynthEffectAt(EffectPos);
    Say(Effect.Name + ': ' + Effect.Words + ' Example: ' + Effect.Example);
    for FieldPos := 0 to High(Effect.Fields) do
    begin
      Line := '  ' + Effect.Fields[FieldPos].Name + ': ';
      case Effect.Fields[FieldPos].DefaultKind of
        sfdNone: Line := Line + 'required';
        sfdNumber, sfdWhole: Line := Line + 'default ' + SynthNumberText(Effect.Fields[FieldPos].DefaultNumber);
        sfdBoolean: Line := Line + 'default ' + BoolToStr(Effect.Fields[FieldPos].DefaultBoolean, 'true', 'false');
        sfdText: Line := Line + 'default ' + SynthQuoted(Effect.Fields[FieldPos].DefaultText);
      end;
      if Effect.Fields[FieldPos].HasRange then
        Line := Line + ', ' + SynthNumberText(Effect.Fields[FieldPos].Low) + ' to ' +
          SynthNumberText(Effect.Fields[FieldPos].High);
      Say(Line + '; ' + Effect.Fields[FieldPos].Words);
    end;
  end;
end;

procedure TSynthCommandRunner.RunSounds;
var
  SoundPos: integer;
  Sound: TSynthSound;
begin
  FAnswer.Add('sounds', SynthSoundsJSON);
  Say(Format('Every sound takes --duration (seconds, its own range), --pitch (%s to %s semitones, default %s),',
    [SynthNumberText(csSynthSoundPitchLow), SynthNumberText(csSynthSoundPitchHigh),
    SynthNumberText(csSynthSoundPitchDefault)]));
  Say(Format('--intensity (%s to %s, default %s) and --seed (0 to %d, default %d).',
    [SynthNumberText(csSynthSoundIntensityLow), SynthNumberText(csSynthSoundIntensityHigh),
    SynthNumberText(csSynthSoundIntensityDefault), csSynthSoundSeedHigh, csSynthSoundSeedDefault]));
  for SoundPos := 0 to SynthSoundCount - 1 do
  begin
    Sound := SynthSoundAt(SoundPos);
    Say(Format('%s (%s s; %s to %s s): %s Use: %s', [Sound.Name, SynthNumberText(Sound.Duration),
      SynthNumberText(Sound.DurationLow), SynthNumberText(Sound.DurationHigh), Sound.Description, Sound.Use]));
  end;
end;

procedure TSynthCommandRunner.RunTemplates;
var
  Dir: string;
  Templates: TJSONArray;
  TemplatePos: integer;
  Item: TJSONObject;
begin
  Dir := TemplateDir;
  Templates := SynthTemplatesJSON(Dir);
  FAnswer.Add('folder', Dir);
  FAnswer.Add('templates', Templates);
  for TemplatePos := 0 to Templates.Count - 1 do
  begin
    Item := Templates.Objects[TemplatePos];
    if Item.Find('problems') <> nil then
      Say(Item.Get('name', '') + ': the template does not read: ' + Item.Arrays['problems'].AsJSON)
    else
      Say(Format('%s: %s - %s, %s BPM, %s, %d bars, %s s, %s. %s', [Item.Get('name', ''), Item.Get('title', ''),
        Item.Get('key', ''), Item.Elements['tempo'].AsString, Item.Get('time', ''), Item.Get('bars', 0),
        Item.Elements['seconds'].AsString, BoolToStr(Item.Get('loop', True), 'loop', 'one-shot'),
        Item.Get('description', '')]));
  end;
end;

procedure TSynthCommandRunner.RunTemplate;
var
  Dir, Text, OutFile: string;
begin
  if Length(FPositional) <> 1 then
    raise ESynthCommandProblem.CreatePlace('command', 'template takes one template name: Synth template NAME ' +
      '(Synth templates lists them)', csExitCommandLine);
  Dir := TemplateDir;
  try
    Text := SynthTemplateText(Dir, FPositional[0]);
  except
    on E: ESynthTemplateRefused do raise ESynthCommandProblem.CreatePlace('template', E.Message);
  end;
  FAnswer.Add('name', FPositional[0]);
  if not HasValue('--out') then
  begin
    if FIsJson then FAnswer.Add('text', Text) else Write(Text);
    Exit;
  end;
  OutFile := ValueOf('--out');
  CheckOutFile(OutFile);
  SynthWriteTextFile(OutFile, Text);
  FAnswer.Add('file', OutFile);
  Say('Wrote ' + OutFile + ' (the template ' + FPositional[0] + ').');
end;

function ProgressionText(Progression: TJSONData): string;
var
  Chords: TJSONArray;
  ChordPos: integer;
  Names: string;
begin
  if not (Progression is TJSONObject) then Exit('');
  Chords := TJSONObject(Progression).Arrays['chords'];
  Result := '';
  Names := '';
  for ChordPos := 0 to Chords.Count - 1 do
  begin
    if ChordPos > 0 then
    begin
      Result := Result + ' ';
      Names := Names + ' ';
    end;
    Result := Result + Chords.Objects[ChordPos].Get('numeral', '');
    Names := Names + Chords.Objects[ChordPos].Get('name', '');
  end;
  Result := Result + ' (' + Names + ')';
end;

function JoinedJSONTexts(Items: TJSONArray): string;
var
  ItemPos: integer;
begin
  Result := '';
  for ItemPos := 0 to Items.Count - 1 do
  begin
    if ItemPos > 0 then Result := Result + ', ';
    Result := Result + Items.Strings[ItemPos];
  end;
end;

procedure TSynthCommandRunner.RunOutline;
var
  ScoreFile, Line: string;
  Data: TJSONData;
  Outline: TJSONObject;
  ItemPos: integer;
  Item: TJSONObject;
begin
  if Length(FPositional) <> 1 then
    raise ESynthCommandProblem.CreatePlace('command', 'outline takes one score file: Synth outline SCORE.json',
      csExitCommandLine);
  ScoreFile := FPositional[0];
  Data := SynthParseScoreJSON(SynthLoadScoreText(ScoreFile), ScoreFile);
  try
    Outline := SynthScoreDataOutlineJSON(SynthReadScoreData(Data, ScoreFile), TJSONObject(Data));
  finally
    Data.Free;
  end;
  FAnswer.Add('score', ScoreFile);
  FAnswer.Add('outline', Outline);
  if FIsJson then Exit;
  Say(Format('%s: %s, %s BPM, %s, %d bars of %s s, %s s, %s; seed %d', [ScoreFile, Outline.Get('key', ''),
    SynthNumberText(Outline.Elements['tempo'].AsFloat), Outline.Get('time', ''), Outline.Get('bars', 0),
    SynthNumberText(Outline.Elements['bar_seconds'].AsFloat), SynthNumberText(Outline.Elements['seconds'].AsFloat),
    BoolToStr(Outline.Get('loop', True), 'loop', 'one-shot'), Outline.Get('seed', 0)]));
  if Outline.Get('title', '') <> '' then Say('Title: ' + Outline.Get('title', ''));
  if Outline.Elements['progression'] is TJSONObject then
    Say('Progression: ' + ProgressionText(Outline.Elements['progression']));
  Say('Sections:');
  for ItemPos := 0 to Outline.Arrays['sections'].Count - 1 do
  begin
    Item := Outline.Arrays['sections'].Objects[ItemPos];
    Line := Format('  %s: bars %d-%d from %s s, %s', [Item.Get('name', ''), Item.Get('first_bar', 0),
      Item.Get('first_bar', 0) + Item.Get('bars', 0) - 1, SynthNumberText(Item.Elements['start'].AsFloat), Item.Get('key', '')]);
    if Item.Elements['progression'] is TJSONObject then
      Line := Line + ': ' + ProgressionText(Item.Elements['progression']);
    if Item.Get('own_progression', False) then Line := Line + ', its own progression';
    Say(Line);
  end;
  Say('Tracks (in mix order):');
  for ItemPos := 0 to Outline.Arrays['tracks'].Count - 1 do
  begin
    Item := Outline.Arrays['tracks'].Objects[ItemPos];
    Line := Format('  %s: %s (%s), plays %s in %s', [Item.Get('name', ''), Item.Get('instrument', ''),
      Item.Get('kind', ''), Item.Get('plays', ''), JoinedJSONTexts(Item.Arrays['sections'])]);
    if Item.Get('plays', '') <> 'chords' then Line := Line + '; steps "' + Item.Get('steps', '') + '"';
    if Item.Arrays['effects'].Count > 0 then Line := Line + '; effects ' + JoinedJSONTexts(Item.Arrays['effects']);
    Say(Line);
  end;
end;

procedure TSynthCommandRunner.RunEdit;
var
  ScoreFile, Text, OutFile: string;
  OpsData: TJSONData;
  Ops: TJSONArray;
  Edited: TSynthEditResult;
  IsUnchanged: boolean;
  Outline, Data: TJSONData;
  ItemPos: integer;
begin
  if Length(FPositional) <> 1 then
    raise ESynthCommandProblem.CreatePlace('command', 'edit takes one score file: Synth edit SCORE.json --ops JSON',
      csExitCommandLine);
  if not HasValue('--ops') then
    raise ESynthCommandProblem.CreatePlace('--ops', 'edit needs --ops: one operation as a JSON object, or a list ' +
      'of them (e.g. --ops ''{"op": "set", "path": "tempo", "value": 100}'')', csExitCommandLine);
  if FIsDryRun and HasValue('--out') then
    raise ESynthCommandProblem.CreatePlace('--out', 'edit --dry-run writes nothing: give --dry-run or --out, not both',
      csExitCommandLine);
  ScoreFile := FPositional[0];
  // Path ops work on any score that is JSON: the score need not read (they may fix it).
  Text := SynthLoadScoreText(ScoreFile);
  try
    OpsData := SynthParseScoreJSON(ValueOf('--ops'), '--ops');
  except
    on E: ESynthScoreProblems do
      raise ESynthCommandProblem.CreatePlace('--ops', 'not JSON: ' + E.Problems[0], csExitCommandLine);
  end;
  if OpsData is TJSONObject then Ops := TJSONArray.Create([OpsData])
  else if (OpsData is TJSONArray) and (OpsData.Count > 0) then Ops := TJSONArray(OpsData)
  else
  begin
    OpsData.Free;
    raise ESynthCommandProblem.CreatePlace('--ops', 'give one operation as a JSON object or a list of them ' +
      '(e.g. [{"op": "set", "path": "tempo", "value": 100}])', csExitCommandLine);
  end;
  try
    try
      Edited := SynthApplyEdits(Text, Ops);
    except
      on E: ESynthEditRefused do raise ESynthCommandProblem.CreatePlace('--ops', E.Message);
    end;
  finally
    Ops.Free;
  end;
  FAnswer.Add('score', ScoreFile);
  FAnswer.Add('dry_run', FIsDryRun);
  FAnswer.Add('labels', SynthStringsJSON(Edited.Labels));
  FAnswer.Add('label', SynthEditLabel('', Edited.Labels));
  FAnswer.Add('notes', SynthStringsJSON(Edited.Notes));
  if FIsDryRun then FAnswer.Add('text', Edited.Text);
  if FIsDryRun and not FIsJson then Write(Edited.Text);
  for ItemPos := 0 to High(Edited.Notes) do Say('Note: ' + Edited.Notes[ItemPos]);
  // The result must read as a score; otherwise its problems are the answer and nothing is written.
  Data := SynthParseScoreJSON(Edited.Text, ScoreFile);
  try
    Outline := SynthScoreDataOutlineJSON(SynthReadScoreData(Data, ScoreFile), TJSONObject(Data));
  finally
    Data.Free;
  end;
  IsUnchanged := SynthSameScoreJSON(Text, Edited.Text);
  FAnswer.Add('unchanged', IsUnchanged);
  FAnswer.Add('outline', Outline);
  if HasValue('--out') then OutFile := ValueOf('--out') else OutFile := ScoreFile;
  // The same score is not written over itself; with --out it is written there all the same.
  if FIsDryRun or (IsUnchanged and (OutFile = ScoreFile)) then
  begin
    FAnswer.Add('file', TJSONNull.Create);
    if IsUnchanged then Say('Unchanged: the operations give the same score; nothing written.');
    Exit;
  end;
  SynthWriteTextFile(OutFile, Edited.Text);
  FAnswer.Add('file', OutFile);
  Say('Wrote ' + OutFile + ': ' + SynthEditLabel('', Edited.Labels) + '.');
end;

// The JSON object in FileName, nil when it is absent or not an object.
function ReadJSONObjectFile(const FileName: string): TJSONObject;
var
  Data: TJSONData;
  Source: TFileStream;
begin
  Result := nil;
  if not FileExists(FileName) then Exit;
  try
    // Session metadata may include several draft scores, each within the score reader's size limit.
    Source := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
    try
      Data := GetJSON(Source);
    finally
      Source.Free;
    end;
  except
    Exit;
  end;
  if Data is TJSONObject then Result := TJSONObject(Data) else Data.Free;
end;

procedure TSynthCommandRunner.RunPropose;
var
  Folder, ReplyText, Text, Summary, InboxFile, Name, RequestId, BaseText: string;
  Session, Request, Notes, Doc, BaseEntry: TJSONObject;
  Versions: TJSONArray;
  Parsed: TSynthAgentReply;
  Explanations: TJSONObject;
  Sorted, OpenIds, Missing, Unknown: TStringArray;
  Base, Current, ItemPos, SortPos: integer;
  Swap: string;
  Stream: TStringStream;

  function HasText(const Items: TStringArray; const Item: string): boolean;
  var
    ItemNo: integer;
  begin
    Result := false;
    for ItemNo := 0 to High(Items) do
      if Items[ItemNo] = Item then Exit(true);
  end;

begin
  if Length(FPositional) <> 1 then
    raise ESynthCommandProblem.CreatePlace('command', 'propose takes one session folder: Synth propose ' +
      'SESSION_FOLDER --reply FILE (the hand-off on the page names the folder)', csExitCommandLine);
  if HasValue('--reply') = HasValue('--ops') then
    raise ESynthCommandProblem.CreatePlace('--reply', 'give --reply FILE (an assistant''s reply as text) or ' +
      '--ops JSON (edit operations), one of the two', csExitCommandLine);
  Folder := ExcludeTrailingPathDelimiter(ExpandFileName(FPositional[0]));
  Session := ReadJSONObjectFile(Folder + DirectorySeparator + 'session.json');
  Request := nil;
  Notes := nil;
  Explanations := nil;
  try
    if (Session = nil) or not (Session.Find('versions') is TJSONArray) or not (Session.Find('id') is TJSONString) then
      raise ESynthCommandProblem.CreatePlace('session', 'there is no studio session in ' + SynthQuoted(Folder) +
        ' (a folder of synth-sessions/ in the web UI''s data folder, with its session.json)');
    Versions := Session.Arrays['versions'];
    Current := 0;
    if Session.Find('current') is TJSONIntegerNumber then Current := Session.Get('current', 0);
    Request := ReadJSONObjectFile(Folder + DirectorySeparator + 'request.json');
    // agent_propose: the base is the pending hand-off's, else the current version.
    if HasValue('--base') then Base := Round(NumberOf('--base', 0, 1, MaxInt, True))
    else if (Request <> nil) and (Request.Find('base') is TJSONIntegerNumber) then Base := Request.Get('base', 0)
    else Base := Current;
    BaseEntry := nil;
    for ItemPos := 0 to Versions.Count - 1 do
      if (Versions[ItemPos] is TJSONObject) and (Versions.Objects[ItemPos].Get('number', 0) = Base) then
        BaseEntry := Versions.Objects[ItemPos];
    if BaseEntry = nil then
      raise ESynthCommandProblem.CreatePlace('--base', Format('session %s has no version %d',
        [Session.Get('id', ''), Base]));
    RequestId := '';
    if (Request <> nil) and (Request.Get('base', 0) = Base) and (Request.Find('id') is TJSONString) then
      RequestId := Request.Get('id', '');
    if HasValue('--reply') then
    begin
      Stream := TStringStream.Create('');
      try
        try
          Stream.LoadFromFile(ValueOf('--reply'));
        except
          on E: Exception do
            raise ESynthCommandProblem.CreatePlace('--reply', 'the file cannot be read (' + E.Message + ')');
        end;
        ReplyText := Stream.DataString;
      finally
        Stream.Free;
      end;
      Parsed := SynthParseAgentReply(ReplyText);
    end
    else
    begin
      Parsed := Default(TSynthAgentReply);
      Parsed.HasBlock := True;
      Parsed.Block := ValueOf('--ops');
    end;
    Explanations := SynthAgentExplanationsJSON(Parsed.NoteIds, Parsed.Lines);
    if BaseEntry.Get('draft', false) then BaseText := BaseEntry.Get('text', '')
    else BaseText := SynthLoadScoreText(Folder + DirectorySeparator + 'versions' +
      DirectorySeparator + Format('v%.4d.json', [Base]));
    Text := SynthAgentProposalText(BaseText, Base, Parsed.HasBlock, Parsed.Block);
    OpenIds := nil;
    Notes := ReadJSONObjectFile(Folder + DirectorySeparator + 'notes.json');
    if (Notes <> nil) and (Notes.Find('notes') is TJSONArray) then
      for ItemPos := 0 to Notes.Arrays['notes'].Count - 1 do
        if (Notes.Arrays['notes'][ItemPos] is TJSONObject) and
          (Notes.Arrays['notes'].Objects[ItemPos].Get('status', '') = 'open') then
          OpenIds := Concat(OpenIds, [Notes.Arrays['notes'].Objects[ItemPos].Get('id', '')]);
    Sorted := nil;
    for ItemPos := 0 to Explanations.Count - 1 do Sorted := Concat(Sorted, [Explanations.Names[ItemPos]]);
    for ItemPos := 1 to High(Sorted) do
      for SortPos := ItemPos downto 1 do
        if Sorted[SortPos] < Sorted[SortPos - 1] then
        begin
          Swap := Sorted[SortPos];
          Sorted[SortPos] := Sorted[SortPos - 1];
          Sorted[SortPos - 1] := Swap;
        end;
    Missing := nil;
    for ItemPos := 0 to High(OpenIds) do
      if not HasText(Sorted, OpenIds[ItemPos]) then Missing := Concat(Missing, [OpenIds[ItemPos]]);
    Unknown := nil;
    for ItemPos := 0 to High(Sorted) do
      if not HasText(OpenIds, Sorted[ItemPos]) then Unknown := Concat(Unknown, [Sorted[ItemPos]]);
    Doc := TJSONObject.Create(['format', csSynthAgentFormat, 'created',
      FormatDateTime('yyyy"-"mm"-"dd"T"hh":"nn":"ss', Now), 'base', Base, 'score', Text]);
    try
      Doc.Add('explanations', Explanations);
      Explanations := nil;
      if SynthCleanAgentSummary(Parsed.Summary, Parsed.HasSummary, Summary) then Doc.Add('summary', Summary)
      else Doc.Add('summary', TJSONNull.Create);
      if SynthCleanAgentName(ValueOf('--agent')) <> '' then Doc.Add('agent', SynthCleanAgentName(ValueOf('--agent')))
      else Doc.Add('agent', TJSONNull.Create);
      if RequestId <> '' then Doc.Add('request', RequestId) else Doc.Add('request', TJSONNull.Create);
      Randomize;
      Name := FormatDateTime('yyyymmdd"-"hhnnss', Now) + '-' + LowerCase(IntToHex(Random($1000000), 6)) + '.json';
      InboxFile := Folder + DirectorySeparator + 'inbox' + DirectorySeparator + Name;
      FAnswer.Add('session', Session.Get('id', ''));
      FAnswer.Add('base', Base);
      FAnswer.Add('dry_run', FIsDryRun);
      FAnswer.Add('explanations', SynthStringsJSON(Sorted));
      FAnswer.Add('missing_notes', SynthStringsJSON(Missing));
      FAnswer.Add('unknown_notes', SynthStringsJSON(Unknown));
      if FIsDryRun then
      begin
        FAnswer.Add('file', TJSONNull.Create);
        Say(Format('The reply makes a proposal from v%d of session %s; nothing written (--dry-run).',
          [Base, Session.Get('id', '')]));
        Exit;
      end;
      ForceDirectories(ExtractFileDir(InboxFile));
      SynthWriteTextFile(InboxFile + '.part', Doc.FormatJSON + LineEnding);
      if not RenameFile(InboxFile + '.part', InboxFile) then
        raise ESynthCommandProblem.CreatePlace('session', 'the file ' + SynthQuoted(InboxFile) + ' cannot be written');
      FAnswer.Add('file', InboxFile);
      FAnswer.Add('next', 'the studio shows it as a new version to A/B (within 1.5 s while the session is ' +
        'open in a page, else when it is opened); the person keeps or discards it');
      Say('Wrote ' + InboxFile + ': a proposal from v' + IntToStr(Base) + '. The studio shows it as a new ' +
        'version to A/B; the person keeps or discards it.');
      if Length(Missing) > 0 then Say('No line for the open notes ' + string.Join(', ', Missing) + '.');
    finally
      Doc.Free;
    end;
  finally
    Explanations.Free;
    Notes.Free;
    Request.Free;
    Session.Free;
  end;
end;

function TSynthCommandRunner.Run: integer;
var
  Problems: TJSONArray;
  ProblemPos, RunExitCode: integer;
  Origin: string;

  procedure Refuse(const Place, Sentence: string; AExitCode: integer);
  begin
    Problems.Add(SynthProblemJSON(Place, Sentence));
    if not FIsJson then WriteLn(StdErr, Place + ': ' + Sentence);
    RunExitCode := AExitCode;
  end;

begin
  RunExitCode := 0;
  Problems := TJSONArray.Create;
  try
    try
      ReadCommandLine;
      FAnswer.Add('command', FCommand);
      if FCommand = 'help' then
      begin
        if FIsJson then FAnswer.Add('commands', SynthStringsJSON(csCommands)) else PrintUsage;
      end
      else if FCommand = 'render' then RunRender
      else if FCommand = 'check' then RunCheck
      else if FCommand = 'sound' then RunSound
      else if FCommand = 'instruments' then RunInstruments
      else if FCommand = 'effects' then RunEffects
      else if FCommand = 'sounds' then RunSounds
      else if FCommand = 'templates' then RunTemplates
      else if FCommand = 'template' then RunTemplate
      else if FCommand = 'outline' then RunOutline
      else if FCommand = 'edit' then RunEdit
      else if FCommand = 'propose' then RunPropose;
    except
      on E: ESynthScoreProblems do
      begin
        FreeAndNil(Problems);
        Problems := SynthProblemsJSON(E);
        Origin := '';
        if Length(FPositional) > 0 then Origin := FPositional[0];
        if not FIsJson then
        begin
          WriteLn(StdErr, Origin, ': ', Problems.Count, ' problem(s) in the score:');
          for ProblemPos := 0 to Problems.Count - 1 do
            WriteLn(StdErr, '  ', Problems.Objects[ProblemPos].Get('place', ''), ': ',
              Problems.Objects[ProblemPos].Get('sentence', ''));
        end;
        RunExitCode := csExitProblems;
      end;
      on E: ESynthCommandProblem do Refuse(E.Place, E.Message, E.ExitCode);
      on E: ESynthSoundRefused do Refuse('sound', E.Message, csExitProblems);
      on E: ESynthTemplateRefused do Refuse('template', E.Message, csExitProblems);
      on E: ESynthEditRefused do Refuse('--ops', E.Message, csExitProblems);
      on E: ESynthAgentRefused do
        if E.Problems <> nil then
        begin
          FreeAndNil(Problems);
          Problems := E.Problems;
          E.Problems := nil;
          if not FIsJson then
            for ProblemPos := 0 to Problems.Count - 1 do
              WriteLn(StdErr, '  ', Problems.Objects[ProblemPos].Get('place', ''), ': ',
                Problems.Objects[ProblemPos].Get('sentence', ''));
          Refuse('reply', E.Message, csExitProblems);
        end
        else Refuse('reply', E.Message, csExitProblems);
      on E: EFCreateError do Refuse('--out', 'the file cannot be written (' + E.Message + ')', csExitProblems);
      on E: Exception do Refuse('program', E.Message, csExitProblems);
    end;
    if FCommand = '' then FAnswer.Add('command', TJSONNull.Create)
    else if FAnswer.Find('command') = nil then FAnswer.Add('command', FCommand);
    Result := RunExitCode;
    FAnswer.Add('ok', Result = 0);
    if Result <> 0 then
    begin
      FAnswer.Add('problems', Problems);
      Problems := nil;
    end;
    if FIsJson then WriteLn(FAnswer.FormatJSON);
  finally
    Problems.Free;
  end;
end;

var
  Runner: TSynthCommandRunner;
begin
  Runner := TSynthCommandRunner.Create;
  try
    ExitCode := Runner.Run;
  finally
    Runner.Free;
  end;
end.
