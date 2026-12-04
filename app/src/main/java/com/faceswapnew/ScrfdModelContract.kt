package com.faceswapnew

import ai.onnxruntime.NodeInfo
import ai.onnxruntime.TensorInfo

/**
 * Identifies the standard SCRFD output groups by tensor shape, not by
 * ONNX output names. This is a compatibility check only; it does not run
 * image preprocessing or face detection.
 */
object ScrfdModelContract {
    fun inspect(
        inputs: Map<String, NodeInfo>,
        outputs: Map<String, NodeInfo>
    ): String {
        val report = StringBuilder("\n\nSCRFD contract check:\n")
        val input = inputs.entries.firstOrNull()
        val inputShape = (input?.value?.info as? TensorInfo)?.shape
        if (inputShape != null && inputShape.size == 4 &&
            inputShape[0] == 1L && inputShape[1] == 3L
        ) {
            report.append("PASS: one NCHW RGB/BGR image input found: ")
                .append(input.key).append(" ").append(inputShape.contentToString()).append("\n")
        } else {
            report.append("CHECK: expected image input shaped [1, 3, height, width]; found ")
                .append(inputShape?.contentToString() ?: "unknown").append("\n")
        }

        val groups = outputs.mapNotNull { (name, node) ->
            val shape = (node.info as? TensorInfo)?.shape ?: return@mapNotNull null
            if (shape.size == 2 && shape[0] > 0L) Triple(name, shape[0], shape[1]) else null
        }
        val expectedCounts = listOf(12800L, 3200L, 800L)
        val scoreNames = mutableListOf<String>()
        val boxNames = mutableListOf<String>()
        val landmarkNames = mutableListOf<String>()

        for (count in expectedCounts) {
            val score = groups.firstOrNull { it.second == count && it.third == 1L }
            val box = groups.firstOrNull { it.second == count && it.third == 4L }
            val landmark = groups.firstOrNull { it.second == count && it.third == 10L }
            if (score != null && box != null && landmark != null) {
                scoreNames += score.first
                boxNames += box.first
                landmarkNames += landmark.first
                report.append("PASS: stride output group for ").append(count)
                    .append(" anchors: score=").append(score.first)
                    .append(", box=").append(box.first)
                    .append(", landmarks=").append(landmark.first).append("\n")
            } else {
                report.append("CHECK: incomplete output group for ").append(count)
                    .append(" anchors\n")
            }
        }

        val complete = scoreNames.size == 3 && boxNames.size == 3 && landmarkNames.size == 3
        report.append(if (complete)
            "SCRFD output layout matches the expected 640x640, 3-stride signature.\n"
        else
            "SCRFD output layout is not fully verified; detection must remain disabled.\n"
        )
        return report.toString()
    }
}
