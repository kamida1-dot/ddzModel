package com.kamida.ddz;

import android.app.Activity;
import android.os.Bundle;
import android.view.ViewGroup;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;

/**
 * 唯一的一个 Activity：把一个全屏 WebView 指向本地网页。
 *
 * 为什么用 WebView 而不是原生控件：
 *   斗地主的规则引擎（assets/js/engine.js）和模型推理（assets/js/lite_net_v2.js、encoding_v2.js）
 *   都是 JS，且已用跨语言夹具与 Python 侧逐项对齐。把界面也放进网页，手机上跑的
 *   就是训练时同一套逻辑；换成 Java 重写反而多出一份可能走样的实现。
 */
public class MainActivity extends Activity {

    private WebView webView;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        webView = new WebView(this);
        WebSettings s = webView.getSettings();
        s.setJavaScriptEnabled(true);          // 必须开：整个应用都跑在 JS 上
        s.setDomStorageEnabled(true);
        s.setAllowFileAccess(true);
        // 素材全部在 assets/ 里，file:// 之间的资源读取要显式放开
        s.setAllowFileAccessFromFileURLs(true);
        s.setAllowUniversalAccessFromFileURLs(true);
        s.setSupportZoom(false);
        s.setBuiltInZoomControls(false);
        webView.setBackgroundColor(0xFF14532D);
        webView.setWebViewClient(new WebViewClient());   // 不让链接跳出到系统浏览器

        webView.loadUrl("file:///android_asset/index.html");

        ViewGroup.LayoutParams lp = new ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT);
        setContentView(webView, lp);
    }

    @Override
    public void onBackPressed() {
        if (webView != null && webView.canGoBack()) {
            webView.goBack();
        } else {
            super.onBackPressed();
        }
    }

    @Override
    protected void onDestroy() {
        if (webView != null) {
            webView.destroy();                 // 不销毁会泄漏 WebView 持有的 Activity
            webView = null;
        }
        super.onDestroy();
    }
}
