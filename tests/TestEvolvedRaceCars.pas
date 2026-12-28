unit TestEvolvedRaceCars;
(*
examples/EvolvedRaceCars puts raceview.js and raceview.css into the program through the committed raceview.res.
This test fails when raceview.res is older than these files. It needs no unit of the example.
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpcunit, testregistry;

type
  TTestEvolvedRaceCars = class(TTestCase)
  private
    // The bytes of a file of the example, without the carriage returns that a checkout on Windows can add.
    function ExampleFile(const FileName: string): string;
  published
    procedure TestResourceHoldsTheScriptAndTheStyles;
  end;

implementation

function TTestEvolvedRaceCars.ExampleFile(const FileName: string): string;
const
  FOLDER = 'examples/EvolvedRaceCars/';
var
  Content: TStringStream;
begin
  Content := TStringStream.Create('');
  try
    if DirectoryExists('../' + FOLDER) then Content.LoadFromFile('../' + FOLDER + FileName)
    else Content.LoadFromFile(FOLDER + FileName);
    Result := StringReplace(Content.DataString, #13, '', [rfReplaceAll]);
  finally
    Content.Free;
  end;
end;

procedure TTestEvolvedRaceCars.TestResourceHoldsTheScriptAndTheStyles;
const
  HINT = ' differs from its copy in raceview.res; racepage.pas says how to make raceview.res again';
var
  Resource: string;
begin
  Resource := ExampleFile('raceview.res');
  AssertTrue('raceview.js' + HINT, Pos(ExampleFile('raceview.js'), Resource) > 0);
  AssertTrue('raceview.css' + HINT, Pos(ExampleFile('raceview.css'), Resource) > 0);
end;

initialization
  RegisterTest(TTestEvolvedRaceCars);
end.
