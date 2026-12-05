package com.rate5.faceswapstudio;

import android.app.Activity;
import android.os.Bundle;
import android.view.Gravity;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.LinearLayout;
import android.widget.TextView;

/**
 * First Android shell for FaceSwap Studio.
 *
 * The actual FaceFusion-compatible model pipeline is not wired in yet.
 * Do not report a successful swap until the detector, recognizer, INSwapper
 * preprocessing/EMAP and compositing stages are integrated and tested.
 */
public final class MainActivity extends Activity {
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setGravity(Gravity.CENTER_HORIZONTAL);
        root.setPadding(28, 48, 28, 28);

        TextView title = new TextView(this);
        title.setText("FaceSwap Studio");
        title.setTextSize(28);
        title.setGravity(Gravity.CENTER);
        root.addView(title, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT));

        TextView status = new TextView(this);
        status.setText("FaceFusion Android foundation\nEngine integration is not installed yet.");
        status.setTextSize(16);
        status.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams statusParams = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT);
        statusParams.topMargin = 24;
        root.addView(status, statusParams);

        CheckBox consent = new CheckBox(this);
        consent.setText("I have permission from everyone whose face appears in the media.");
        consent.setTextSize(15);
        LinearLayout.LayoutParams consentParams = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT);
        consentParams.topMargin = 32;
        root.addView(consent, consentParams);

        Button start = new Button(this);
        start.setText("Start");
        start.setEnabled(false);
        start.setOnClickListener(view -> status.setText(
                "The FaceFusion-compatible processing engine is not connected yet."));
        LinearLayout.LayoutParams buttonParams = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT);
        buttonParams.topMargin = 20;
        root.addView(start, buttonParams);

        consent.setOnCheckedChangeListener((button, checked) -> start.setEnabled(checked));

        TextView note = new TextView(this);
        note.setText("Use only with the permission of everyone depicted. This app is not for non-consensual intimate imagery or explicit sexual face swaps. The checkbox is an acknowledgement, not proof of consent.");
        note.setTextSize(12);
        LinearLayout.LayoutParams noteParams = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT);
        noteParams.topMargin = 28;
        root.addView(note, noteParams);

        setContentView(root);
    }
}
