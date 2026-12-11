fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg=/lib/x86_64-linux-gnu/libzstd.so.1");
        println!("cargo:rustc-link-arg=/lib/x86_64-linux-gnu/liblzma.so.5");
        println!("cargo:rustc-link-arg=/lib/x86_64-linux-gnu/libbrotlienc.so.1");
        println!("cargo:rustc-link-arg=/lib/x86_64-linux-gnu/libbrotlidec.so.1");
        println!("cargo:rustc-link-arg=/lib/x86_64-linux-gnu/libwebp.so.7");
        println!("cargo:rustc-link-arg=/lib/x86_64-linux-gnu/libz.so.1");
    }
}
