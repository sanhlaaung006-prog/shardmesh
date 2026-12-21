package io.shardmesh;

/**
 * JNI surface of the Rust engine + node session layer.
 * Every method returns a JSON string (single bridge channel).
 */
public final class Engine {
    private Engine() {}

    static {
        System.loadLibrary("shardmesh");
    }

    /** Permanent device token: created once at {@code path}, never resets. */
    public static native String tokenLoad(String path);

    /** {"ok":true,"value":"shardmesh x.y.z (rust engine)"} */
    public static native String version();

    /** Real 4-layer demo forward pass. */
    public static native String demoInfer();

    /** Start host hub on TCP port. Token file lives at {@code tokenPath}. */
    public static native String nodeHostStart(int port, String tokenPath);

    /** Partition the demo model and distribute shards to volunteers. */
    public static native String nodeDistribute();

    /** Run the distributed pipeline over a prompt (demo tokenization). */
    public static native String nodeRun(String prompt);

    /** Dial the host and serve assigned shards. */
    public static native String nodeVolunteerStart(String addr, String tokenPath);

    /** Host/volunteer session status. */
    public static native String nodeStatus();
}
