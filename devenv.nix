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
}
