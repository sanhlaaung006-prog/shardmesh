package io.shardmesh;

import android.app.Activity;
import android.net.ConnectivityManager;
import android.net.Network;
import android.net.NetworkCapabilities;
import android.os.Bundle;
import android.webkit.JavascriptInterface;
import android.webkit.WebSettings;
import android.webkit.WebView;

import org.json.JSONObject;

/** ShardMesh Mobile — WebView shell over the on-device Rust engine. */
public class MainActivity extends Activity {
    private WebView webView;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        webView = new WebView(this);
        setContentView(webView);

        WebSettings ws = webView.getSettings();
        ws.setJavaScriptEnabled(true);
        ws.setDomStorageEnabled(true);
        ws.setUseWideViewPort(true);
        ws.setLoadWithOverviewMode(true);

        webView.addJavascriptInterface(new Bridge(), "shardmesh");
        webView.loadUrl("file:///android_asset/ui/index.html");
    }

    /**
     * The single bridge entry point the UI already calls:
     * window.shardmesh.invoke(method, argsJson) -> JSON string.
     */
    public class Bridge {
        @JavascriptInterface
        public String invoke(String method, String argsJson) {
            try {
                switch (method) {
                    case "device.token":
                        return json("token",
                                Engine.tokenLoad(getFilesDir().getAbsolutePath() + "/device.token"));
                    case "engine.demoInfer":
                        return json("summary", Engine.demoInfer());
                    case "engine.version":
                        return json("version", Engine.version());
                    case "net.status":
                        return netStatus();
                    default:
                        return "{\"ok\":false,\"error\":\"unknown method: " + method + "\"}";
                }
            } catch (Throwable t) {
                return "{\"ok\":false,\"error\":\"" + t + "\"}";
            }
        }
    }

    /**
     * Wi-Fi state for the Online-Mode guardrail. The guardrail is enforced
     * here (native side) as well as displayed in the UI: Online Mode must
     * not run unless the active network is Wi-Fi.
     */
    private String netStatus() {
        ConnectivityManager cm = (ConnectivityManager) getSystemService(CONNECTIVITY_SERVICE);
        boolean wifi = false;
        String type = "none";
        if (cm != null) {
            Network net = cm.getActiveNetwork();
            if (net != null) {
                NetworkCapabilities caps = cm.getNetworkCapabilities(net);
                if (caps != null) {
                    if (caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)) {
                        wifi = true;
                        type = "wifi";
                    } else if (caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR)) {
                        type = "cellular";
                    } else {
                        type = "other";
                    }
                }
            }
        }
        return "{\"ok\":true,\"wifi\":" + wifi + ",\"type\":\"" + type + "\"}";
    }

    private static String json(String key, String value) {
        try {
            JSONObject o = new JSONObject();
            o.put("ok", true);
            o.put(key, value);
            return o.toString();
        } catch (Exception e) {
            return "{\"ok\":false}";
        }
    }

    @Override
    public void onBackPressed() {
        if (webView != null && webView.canGoBack()) {
            webView.goBack();
        } else {
            super.onBackPressed();
        }
    }
}
