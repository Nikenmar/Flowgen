plugins {
    id("java")
    id("net.neoforged.moddev") version "2.0.141"
}

fun prop(key: String): String = providers.gradleProperty(key).get()

group = "com.nikenmar"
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
            ideName = "Flowgen Client"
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
// Holds the shaderc native library so its contents can be unpacked into this jar rather
// than nested as a jar of its own; see the comment on the dependency below.
val shadercNatives: Configuration by configurations.creating {
    isTransitive = false
}

dependencies {
    compileOnly("net.caffeinemc:sodium-neoforge-mod:${prop("sodium_version")}")

    testImplementation(platform("org.junit:junit-bom:5.11.4"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
    testRuntimeOnly("com.google.code.gson:gson:2.10.1")
    testRuntimeOnly("org.joml:joml:1.10.5")
    testRuntimeOnly("org.lwjgl:lwjgl:${prop("lwjgl_version")}")
    testRuntimeOnly("org.lwjgl:lwjgl:${prop("lwjgl_version")}:natives-windows")
    testRuntimeOnly("org.lwjgl:lwjgl-shaderc:${prop("lwjgl_version")}:natives-windows")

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
    // The natives are NOT nested. NeoForge's jar-in-jar names a nested jar by its group
    // and artifact and nothing else, so the bindings and their natives - same module, one
    // with a classifier - arrive under the same name, and the loader keeps one of them.
    // It kept the natives, and the game refused to start with "org.lwjgl.shaderc not
    // found, required by org.lwjgl.shaderc.natives". The library itself is unpacked into
    // this jar instead, at the path LWJGL looks for on the classpath.
    shadercNatives("org.lwjgl:lwjgl-shaderc:${prop("lwjgl_version")}:natives-windows")

    jarJar(implementation("org.lwjgl:lwjgl-vulkan:${prop("lwjgl_version")}") {
        isTransitive = false
        version {
            strictly("[${prop("lwjgl_version")},4.0)")
            prefer(prop("lwjgl_version"))
        }
    })
}

// LWJGL finds a native by asking the classpath for windows/x64/org/lwjgl/<name>, so the
// library only has to be at that path inside some jar on the classpath. Ours will do.
tasks.named<Jar>("jar") {
    from("LICENSE", "THIRD_PARTY_LICENSES.txt")
    from(provider { shadercNatives.map(::zipTree) }) {
        include("windows/**")
    }
}

tasks.withType<JavaCompile>().configureEach {
    options.encoding = "UTF-8"
    options.release = 21
}

tasks.named<Test>("test") {
    useJUnitPlatform()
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
