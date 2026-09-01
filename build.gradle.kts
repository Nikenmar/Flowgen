plugins {
    id("java")
    id("net.neoforged.moddev") version "2.0.141"
}

fun prop(key: String): String = providers.gradleProperty(key).get()

group = "com.nknmr"
version = prop("mod_version")

base {
    archivesName = "${prop("mod_id")}-neoforge-${prop("minecraft_version")}"
}

java {
    toolchain.languageVersion = JavaLanguageVersion.of(21)
}

repositories {
    mavenCentral()
    // Sodium replaces the vanilla video settings screen outright, so its config API is the
    // only way to be reachable from the menu players actually open. Compiled against, never
    // bundled, and every use of it is guarded for packs without Sodium.
    maven("https://maven.caffeinemc.net/releases") {
        content { includeGroup("net.caffeinemc") }
    }
    maven("https://maven.caffeinemc.net/snapshots") {
        content { includeGroup("net.caffeinemc") }
    }
}

neoForge {
    version = prop("neoforge_version")

    parchment {
        minecraftVersion = prop("parchment_mc")
        mappingsVersion = prop("parchment_version")
    }

    runs {
        create("client") {
            client()
            ideName = "LSFGMine Client"
            gameDirectory = project.file("run")
            jvmArgument("-Xmx4G")
        }
    }

    mods {
        create(prop("mod_id")) {
            sourceSet(sourceSets.main.get())
        }
    }
}

// Minecraft ships LWJGL core/glfw/opengl but not the Vulkan bindings, so they travel
// inside our jar. Vulkan itself is loaded from the system (vulkan-1.dll); this artifact
// is pure Java bindings with no natives of its own.
dependencies {
    compileOnly("net.caffeinemc:sodium-neoforge-mod:${prop("sodium_version")}")

    // jarJar only packs the built artifact, so the development client would launch without
    // the Vulkan bindings and fail exactly where a user never would.
    "additionalRuntimeClasspath"("org.lwjgl:lwjgl-vulkan:${prop("lwjgl_version")}")
    "additionalRuntimeClasspath"("org.lwjgl:lwjgl-shaderc:${prop("lwjgl_version")}")
    "additionalRuntimeClasspath"("org.lwjgl:lwjgl-shaderc:${prop("lwjgl_version")}:natives-windows")

    // Compiles the compositing shader at runtime. Vulkan takes only SPIR-V, and the one
    // shader this mod writes itself has to come from somewhere.
    jarJar(implementation("org.lwjgl:lwjgl-shaderc:${prop("lwjgl_version")}") {
        isTransitive = false
        version {
            strictly("[${prop("lwjgl_version")},4.0)")
            prefer(prop("lwjgl_version"))
        }
    })
    jarJar(implementation("org.lwjgl:lwjgl-shaderc:${prop("lwjgl_version")}:natives-windows") {
        isTransitive = false
        version {
            strictly("[${prop("lwjgl_version")},4.0)")
            prefer(prop("lwjgl_version"))
        }
    })

    jarJar(implementation("org.lwjgl:lwjgl-vulkan:${prop("lwjgl_version")}") {
        isTransitive = false
        version {
            strictly("[${prop("lwjgl_version")},4.0)")
            prefer(prop("lwjgl_version"))
        }
    })
}

tasks.withType<JavaCompile>().configureEach {
    options.encoding = "UTF-8"
    options.release = 21
}

tasks.withType<ProcessResources>().configureEach {
    val expansions = mapOf(
        "mod_id" to prop("mod_id"),
        "mod_name" to prop("mod_name"),
        "mod_version" to prop("mod_version"),
        "mod_license" to prop("mod_license"),
        "mod_authors" to prop("mod_authors"),
        "minecraft_version" to prop("minecraft_version"),
        "neoforge_version" to prop("neoforge_version")
    )
    inputs.properties(expansions)
    filesMatching("META-INF/neoforge.mods.toml") {
        expand(expansions)
    }
}
