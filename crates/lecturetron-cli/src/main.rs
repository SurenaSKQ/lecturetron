use std::process::ExitCode;

use clap::{Parser, Subcommand};
use lecturetron_config::EffectiveConfig;
use lecturetron_ops::{
    DoctorReport, ModelCatalogReport, OpsError, ProfileSummary, doctor_report, effective_config,
    model_catalog, profile_catalog,
};
use serde::Serialize;
use thiserror::Error;

#[derive(Debug, Parser)]
#[command(
    name = "lecturetron",
    version,
    about = "Local long-form transcription workflows"
)]
struct Cli {
    #[arg(long, global = true, help = "Print versioned JSON output")]
    json: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    Doctor,
    Models,
    Profiles,
    Config {
        #[command(subcommand)]
        command: ConfigCommand,
    },
}

#[derive(Debug, Subcommand)]
enum ConfigCommand {
    Validate {
        #[arg(long)]
        profile: Option<String>,
    },
}

#[derive(Serialize)]
#[serde(tag = "kind", content = "data", rename_all = "snake_case")]
enum Output {
    Doctor(DoctorReport),
    Models(ModelCatalogReport),
    Profiles(Vec<ProfileSummary>),
    EffectiveConfig(EffectiveConfig),
}

#[derive(Serialize)]
struct JsonEnvelope {
    schema_version: u32,
    result: Output,
}

#[derive(Debug, Error)]
enum CliError {
    #[error(transparent)]
    Ops(#[from] OpsError),
    #[error("could not serialize JSON output: {0}")]
    Json(#[from] serde_json::Error),
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("lecturetron: {error}");
            ExitCode::from(2)
        }
    }
}

fn run(cli: Cli) -> Result<(), CliError> {
    let output = match cli.command {
        Command::Doctor => Output::Doctor(doctor_report()),
        Command::Models => Output::Models(model_catalog()),
        Command::Profiles => Output::Profiles(profile_catalog()),
        Command::Config {
            command: ConfigCommand::Validate { profile },
        } => Output::EffectiveConfig(effective_config(profile.as_deref())?),
    };

    if cli.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&JsonEnvelope {
                schema_version: 1,
                result: output,
            })?
        );
    } else {
        print_text(output);
    }
    Ok(())
}

fn print_text(output: Output) {
    match output {
        Output::Doctor(report) => print_doctor(report),
        Output::Models(report) => print_models(report),
        Output::Profiles(profiles) => {
            for profile in profiles {
                println!("{:<14} {}", profile.name, profile.description);
            }
        }
        Output::EffectiveConfig(config) => {
            println!("Configuration is valid.");
            println!(
                "Model: {}",
                config.model.model_id.as_deref().unwrap_or("automatic")
            );
            println!("Device: {:?}", config.model.device);
            match config.model.max_vram_gb {
                Some(budget) => println!("VRAM budget: {budget:.1} GB"),
                None => println!("VRAM budget: automatic"),
            }
            println!("Chunk target: {} seconds", config.chunking.target_seconds);
            println!("Maximum chunk: {} seconds", config.chunking.max_seconds);
        }
    }
}

fn print_doctor(report: DoctorReport) {
    println!(
        "Platform: {} {}",
        report.operating_system, report.architecture
    );
    println!("CPU inference: available");
    if report.devices.is_empty() {
        println!("GPU devices: none reported");
    } else {
        for device in report.devices {
            println!(
                "GPU/device: {} | {:?} | {:?} | {}",
                device.name, device.api, device.kind, device.driver
            );
        }
    }
    if let Some(error) = report.device_probe_error {
        println!("Device probe: {error}");
    }
}

fn print_models(report: ModelCatalogReport) {
    println!("Engine: {}", report.engine);
    for model in report.models {
        println!(
            "{:<24} {:<14} {:<22} {:>8} bytes  Persian: {}  Word timing: {}  Candidate",
            model.id,
            model.family,
            model.languages,
            model.artifact_bytes,
            if model.supports_persian { "yes" } else { "no" },
            if model.word_timing { "yes" } else { "no" },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_profile_and_json_commands() {
        let cli = Cli::try_parse_from(["lecturetron", "--json", "profiles"])
            .expect("profile command is valid");

        assert!(cli.json);
        assert!(matches!(cli.command, Command::Profiles));
    }

    #[test]
    fn parses_profile_validation() {
        let cli = Cli::try_parse_from([
            "lecturetron",
            "config",
            "validate",
            "--profile",
            "tiny-vram",
        ])
        .expect("config command is valid");

        assert!(matches!(
            cli.command,
            Command::Config {
                command: ConfigCommand::Validate { profile: Some(name) }
            } if name == "tiny-vram"
        ));
    }
}
