package io.shardmesh;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.Context;
import android.net.ConnectivityManager;
import android.net.NetworkCapabilities;
import android.os.Bundle;
import android.webkit.JavascriptInterface;
import android.webkit.WebSettings;
import android.webkit.WebView;

import org.json.JSONObject;

/**
 * ShardMesh host shell — loads the Material You web UI and routes its
 * {@code invoke(method, argsJson)} bridge calls into the Rust engine and the
 * node session layer. The Wi-Fi guardrail lives here: Online mode is hard
 * blocked on cellular (ConnectivityManager, every call).
 */
public final class MainActivity extends Activity {
    private WebView web;
    private String tokenPath;

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        tokenPath = getFilesDir() + "/device.token";
        web = new WebView(this);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        setContentView(web);
        web.addJavascriptInterface(new Bridge(), "Android");
        web.loadUrl("file:///android_asset/ui/index.html");
    }

    final class Bridge {
        @JavascriptInterface
        public String invoke(String method, String argsJson) {
            try {
                JSONObject args = new JSONObject(argsJson == null ? "{}" : argsJson);
                switch (method) {
                    case "device.token":
                        return Engine.tokenLoad(tokenPath);
                    case "engine.version":
                        return Engine.version();
                    case "engine.demoInfer":
                        return Engine.demoInfer();
                    case "net.status":
                        return netStatus();
                    case "host.start": {
                        int port = args.optInt("port", 7780);
                        return Engine.nodeHostStart(port, tokenPath);
                    }
                    case "host.distribute":
                        return Engine.nodeDistribute();
                    case "host.run":
                        return Engine.nodeRun(args.optString("prompt", "hello shardmesh"));
                    case "volunteer.start":
                        return Engine.nodeVolunteerStart(args.optString("addr", "auto-hotspot"), tokenPath);
                    case "node.status":
                        return Engine.nodeStatus();
                    default:
                        return "{\"ok\":false,\"error\":\"unknown method: " + method + "\"}";
                }
            } catch (Exception e) {
                return "{\"ok\":false,\"error\":\"" + e + "\"}";
            }
        }
    }

    /** Wi-Fi / cellular / none — powers the UI badge and the Wi-Fi guardrail. */
    private String netStatus() {
        ConnectivityManager cm =
                (ConnectivityManager) getSystemService(Context.CONNECTIVITY_SERVICE);
        boolean wifi = false, cellular = false;
        if (cm != null) {
            NetworkCapabilities nc = cm.getNetworkCapabilities(cm.getActiveNetwork());
            if (nc != null) {
                wifi = nc.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)
                        || nc.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET);
                cellular = nc.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR);
            }
        }
        return "{\"ok\":true,\"wifi\":" + wifi + ",\"cellular\":" + cellular + "}";
    }
}
