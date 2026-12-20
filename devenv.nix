{
  pkgs,
  lib,
  config,
  inputs,
  ...
}:

{
  packages = [
    pkgs.ruff
    pkgs.pyrefly
  ];
  languages.python = {
    enable = true;
    uv.enable = true;
    uv.sync.enable = true;
    libraries = with pkgs; [
      stdenv.cc.cc.lib
      zlib
    ];
  };

}
