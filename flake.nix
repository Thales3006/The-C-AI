{
  description = "MLP (Multi-Layer Perceptron) in C";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      packages = forAllSystems (pkgs: rec {
        mlp = pkgs.stdenv.mkDerivation {
          pname = "mlp";
          version = "0.1.0";
          src = ./.;

          nativeBuildInputs = [ pkgs.makeWrapper ];

          installPhase = ''
            runHook preInstall
            install -Dm755 mlp $out/libexec/mlp
            mkdir -p $out/share/mlp
            cp -r mnist $out/share/mlp/mnist
            makeWrapper $out/libexec/mlp $out/bin/mlp --chdir $out/share/mlp
            runHook postInstall
          '';

          meta.mainProgram = "mlp";
        };
        default = mlp;
      });

      apps = forAllSystems (pkgs: rec {
        mlp = {
          type = "app";
          program = "${self.packages.${pkgs.stdenv.hostPlatform.system}.mlp}/bin/mlp";
        };
        default = mlp;
      });

      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = [ pkgs.gcc pkgs.gnumake pkgs.gdb ];
        };
      });
    };
}
