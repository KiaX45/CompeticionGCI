{
  description = "Modelo predictivo";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.05";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = [
          (pkgs.python312.withPackages (ps: with ps; [
            numpy
            pandas
            scikit-learn
            matplotlib
            lightgbm
            optuna
            xgboost 
          ]))
          pkgs.rustc
          pkgs.cargo
          pkgs.rustfmt
          pkgs.clippy
          pkgs.maturin
        ];
      };
    };
}