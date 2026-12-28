{ pkgs, ... }:

{
  # https://devenv.sh/packages/
  packages = with pkgs; [
    git
  ];

  # https://devenv.sh/languages/
  languages.python = {
    enable = true;
    uv.enable = true;
  };

  # https://devenv.sh/git-hooks/
  git-hooks.hooks = {
    end-of-file-fixer.enable = true;
    trim-trailing-whitespace.enable = true;
    ruff.enable = true;
    ruff-format.enable = true;
    nixfmt.enable = true;
  };

  # See full reference at https://devenv.sh/reference/options/
}
