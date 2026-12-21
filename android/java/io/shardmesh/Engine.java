package io.shardmesh;

/** JNI bridge to the Rust engine (libshardmesh.so). */
public final class Engine {
    static {
        System.loadLibrary("shardmesh");
    }

    private Engine() {}

    /** Permanent device token (never resets — persisted at the given path). */
    public static native String tokenLoad(String path);

    /** Runs a real forward pass of the shardable engine on-device. */
    public static native String demoInfer();

    /** Rust core version string. */
    public static native String version();
}
