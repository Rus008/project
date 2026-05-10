package com.google.mediapipe.examples.objectdetection

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp
import java.nio.ByteBuffer

class YoloDetector(private val context: Context) {
    private var interpreter: Interpreter? = null
    private val modelName = "yolov8n_float32.tflite"

    val labels = listOf("person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush")

    init {
        val model = FileUtil.loadMappedFile(context, modelName)
        interpreter = Interpreter(model)
    }

    fun detect(bitmap: Bitmap): List<DetectionResult> {
        val imageProcessor = ImageProcessor.Builder()
            .add(ResizeOp(640, 640, ResizeOp.ResizeMethod.BILINEAR))
            .build()

        var tensorImage = TensorImage.fromBitmap(bitmap)
        tensorImage = imageProcessor.process(tensorImage)

        val output = Array(1) { Array(84) { FloatArray(8400) } }

        interpreter?.run(tensorImage.buffer, output)

        val results = mutableListOf<DetectionResult>()
        for (i in 0 until 8400) {
            var maxConfidence = 0f
            var classId = -1

            for (c in 0 until 80) {
                if (output[0][c + 4][i] > maxConfidence) {
                    maxConfidence = output[0][c + 4][i]
                    classId = c
                }
            }

            if (maxConfidence > 0.5f) {
                results.add(DetectionResult(labels[classId], maxConfidence))
            }
        }
        return results.distinctBy { it.label }
    }
}

data class DetectionResult(val label: String, val confidence: Float)
