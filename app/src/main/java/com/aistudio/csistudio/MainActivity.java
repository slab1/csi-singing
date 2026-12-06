package com.aistudio.csistudio;

import android.app.Activity;
import android.os.Bundle;
import android.webkit.WebView;

public class MainActivity extends Activity {
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        WebView webView = new WebView(this);
        webView.getSettings().setJavaScriptEnabled(true);
        webView.loadUrl("https://ais-dev-5xynqa2oop4ivdptash5od-90560508044.europe-west2.run.app");
        setContentView(webView);
    }
}
