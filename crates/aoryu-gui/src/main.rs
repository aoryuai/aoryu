use aoryu_gui::run_gui;

fn main() {
    if let Err(e) = run_gui() {
        eprintln!("Erro ao iniciar a GUI do AORYU: {}", e);
        std::process::exit(1);
    }
}
