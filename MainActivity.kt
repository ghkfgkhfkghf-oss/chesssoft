package com.example.checkmateanalyzer

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.graphics.Typeface
import android.graphics.Color
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import android.provider.MediaStore
import android.view.Gravity
import android.widget.*
import java.io.File
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private val pickImage = 41
    private lateinit var fen: EditText
    private lateinit var output: TextView
    private lateinit var preview: ImageView
    private lateinit var depth: SeekBar
    private var selectedBitmap: Bitmap? = null
    private var engine: Process? = null
    private var writer: java.io.BufferedWriter? = null
    private var reader: java.io.BufferedReader? = null
    private val startFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(20,18,20,16) }
        root.addView(TextView(this).apply { text="Chess Study Analyzer"; textSize=24f; setTypeface(null,Typeface.BOLD) })
        root.addView(TextView(this).apply { text="Import a board screenshot, verify the position, then analyze with Stockfish."; textSize=14f })
        val import = Button(this).apply { text="Import board screenshot" }
        root.addView(import)
        preview = ImageView(this).apply { adjustViewBounds=true; maxHeight=420; scaleType=ImageView.ScaleType.FIT_CENTER }
        root.addView(preview, LinearLayout.LayoutParams(-1,240))
        import.setOnClickListener {
            val intent=Intent(Intent.ACTION_OPEN_DOCUMENT).apply { type="image/*"; addCategory(Intent.CATEGORY_OPENABLE) }
            startActivityForResult(intent,pickImage)
        }
        root.addView(Button(this).apply {
            text="Recognize pieces from image"
            setOnClickListener {
                val bitmap=selectedBitmap
                if(bitmap==null){output.text="Import a board screenshot first.";return@setOnClickListener}
                isEnabled=false; output.text="Recognizing board on device…"
                worker.execute {
                    val result=runCatching { recognizePosition(bitmap) }
                    runOnUiThread {
                        if(result.isSuccess){
                            val recognized=result.getOrThrow()
                            fen.setText(recognized.first)
                            output.text="Recognition finished. Mean confidence: ${"%.0f".format(recognized.second*100)}%. Check the FEN before analysis; turn/castling/en-passant are defaults."
                        } else output.text="Recognition failed: ${result.exceptionOrNull()?.message}"
                        isEnabled=true
                    }
                }
            }
        })
        root.addView(TextView(this).apply { text="FEN position (verify/edit after inspecting screenshot)"; setPadding(0,12,0,4) })
        fen=EditText(this).apply { setText(startFen); textSize=12f; minLines=3; gravity=Gravity.TOP }
        root.addView(fen)
        depth=SeekBar(this).apply { max=24; progress=14 }
        val depthLabel=TextView(this).apply { text="Search depth: 14" }
        root.addView(depthLabel); root.addView(depth)
        depth.setOnSeekBarChangeListener(object:SeekBar.OnSeekBarChangeListener{
            override fun onProgressChanged(s:SeekBar?,p:Int,u:Boolean){depthLabel.text="Search depth: ${p.coerceAtLeast(1)}"}
            override fun onStartTrackingTouch(s:SeekBar?){}
            override fun onStopTrackingTouch(s:SeekBar?){}
        })
        root.addView(Button(this).apply {
            text="Analyze position"
            setOnClickListener {
                val position=fen.text.toString().trim()
                if(!validFen(position)){output.text="Invalid FEN. Please correct the position.";return@setOnClickListener}
                isEnabled=false; output.text="Running Stockfish…"
                worker.execute {
                    val result=runCatching{analyzeWithStockfish(position,depth.progress.coerceAtLeast(1))}
                        .getOrElse{"Engine error: ${it.message}"}
                    runOnUiThread{output.text=result;isEnabled=true}
                }
            }
        })
        output=TextView(this).apply{text="Ready. Import a screenshot or paste a FEN.";textSize=15f;setPadding(0,12,0,0)}
        root.addView(ScrollView(this).apply{addView(output)},LinearLayout.LayoutParams(-1,0,1f))
        setContentView(root)
    }

    @Deprecated("Deprecated in Android API; retained for broad device compatibility")
    override fun onActivityResult(requestCode:Int,resultCode:Int,data:Intent?){
        super.onActivityResult(requestCode,resultCode,data)
        if(requestCode==pickImage && resultCode==RESULT_OK){
            val uri=data?.data?:return
            try {
                contentResolver.takePersistableUriPermission(uri,Intent.FLAG_GRANT_READ_URI_PERMISSION)
                val bitmap=if(android.os.Build.VERSION.SDK_INT>=28)
                    ImageDecoder.decodeBitmap(ImageDecoder.createSource(contentResolver,uri))
                else @Suppress("DEPRECATION") MediaStore.Images.Media.getBitmap(contentResolver,uri)
                selectedBitmap=bitmap
                preview.setImageBitmap(bitmap)
                output.text="Screenshot loaded (${bitmap.width}×${bitmap.height}). Tap Recognize pieces from image. Best results: a clear, straight-on 2D board screenshot with the board filling most of the image."
            } catch(e:Exception){ output.text="Could not open image: ${e.message}" }
        }
    }


    // ChessQueries Lite model: 644x644 RGB, ImageNet normalization, output [1,64,13].
    // Class order is .PNBRQKpnbrqk; squares are a8 through h1.
    private fun recognizePosition(source: Bitmap): Pair<String, Float> {
        val modelFile=File(filesDir,"chessquerieslite-vits-644-int8.onnx")
        if(!modelFile.exists()) assets.open("models/chessquerieslite-vits-644-int8.onnx").use { input -> modelFile.outputStream().use { input.copyTo(it) } }
        val env=OrtEnvironment.getEnvironment()
        val options=OrtSession.SessionOptions()
        val session=env.createSession(modelFile.absolutePath,options)
        try {
            val scaled=Bitmap.createScaledBitmap(source,644,644,true)
            val input=FloatArray(3*644*644)
            val pixels=IntArray(644*644); scaled.getPixels(pixels,0,644,0,0,644,644)
            val mean=floatArrayOf(0.485f,0.456f,0.406f); val std=floatArrayOf(0.229f,0.224f,0.225f)
            for(i in pixels.indices){
                val px=pixels[i]
                val r=Color.red(px)/255f; val g=Color.green(px)/255f; val b=Color.blue(px)/255f
                input[i]=(r-mean[0])/std[0]
                input[644*644+i]=(g-mean[1])/std[1]
                input[2*644*644+i]=(b-mean[2])/std[2]
            }
            val tensor=ai.onnxruntime.OnnxTensor.createTensor(env,FloatBuffer.wrap(input),longArrayOf(1,3,644,644))
            try {
                val result=session.run(mapOf(session.inputNames.first() to tensor))
                try {
                    val raw=result[0].value as Array<*>
                    val rows=raw[0] as Array<*>
                    val symbols=".PNBRQKpnbrqk"
                    val board=StringBuilder(); var confidenceSum=0f
                    for(rank in 0 until 8){
                        var empty=0
                        for(file in 0 until 8){
                            val logits=rows[rank*8+file] as FloatArray
                            val max=logits.maxOrNull() ?: 0f
                            val exps=FloatArray(logits.size){ kotlin.math.exp((logits[it]-max).toDouble()).toFloat() }
                            val total=exps.sum(); var best=0
                            for(j in 1 until exps.size) if(exps[j]>exps[best]) best=j
                            confidenceSum += if(total>0) exps[best]/total else 0f
                            val piece=symbols[best]
                            if(piece=='.') empty++ else { if(empty>0){board.append(empty);empty=0};board.append(piece) }
                        }
                        if(empty>0)board.append(empty)
                        if(rank<7)board.append('/')
                    }
                    val confidence=confidenceSum/64f
                    if(confidence<0.5f) throw IllegalStateException("Low confidence (${"%.2f".format(confidence)}). Use a clearer, tightly cropped board image.")
                    return Pair("$board w KQkq - 0 1",confidence)
                } finally { result.close() }
            } finally { tensor.close() }
        } finally { session.close(); options.close() }
    }

    private fun validFen(value:String):Boolean{
        val a=value.split(Regex("\\s+")); if(a.size !in 4..6)return false
        val ranks=a[0].split("/"); if(ranks.size!=8 || a[1] !in listOf("w","b"))return false
        if(!Regex("^(?:-|K?Q?k?q?)$").matches(a[2]))return false
        if(!Regex("^(?:-|[a-h][36])$").matches(a[3]))return false
        return ranks.all{r->var n=0;r.forEach{c->if(c in '1'..'8')n+=c.digitToInt() else if(c in "prnbqkPRNBQK")n++ else return@all false};n==8} &&
            a[0].count{it=='K'}==1 && a[0].count{it=='k'}==1
    }

    @Synchronized private fun analyzeWithStockfish(position:String,searchDepth:Int):String{
        val binary=installEngine()
        engine=ProcessBuilder(binary.absolutePath).redirectErrorStream(true).start()
        writer=engine!!.outputStream.bufferedWriter();reader=engine!!.inputStream.bufferedReader()
        fun send(s:String){writer!!.write(s);writer!!.newLine();writer!!.flush()}
        fun waitFor(token:String,timeout:Long=15000):List<String>{
            val lines= mutableListOf<String>();val end=System.currentTimeMillis()+timeout
            while(System.currentTimeMillis()<end){
                if(reader!!.ready()){val line=reader!!.readLine()?:break;lines.add(line);if(line.startsWith(token))return lines}
                else Thread.sleep(20)
            };throw IllegalStateException("Stockfish timeout: $token")
        }
        try{
            send("uci");waitFor("uciok");send("isready");waitFor("readyok")
            send("setoption name Threads value 2");send("setoption name Hash value 128")
            send("position fen $position");send("go depth $searchDepth")
            val lines=waitFor("bestmove",120000)
            val info=lines.lastOrNull{it.startsWith("info ")&&it.contains(" score ")}
            val best=lines.lastOrNull{it.startsWith("bestmove ")}?:"bestmove unavailable"
            val score=info?.let{val m=Regex("""score (cp|mate) (-?\d+)""").find(it)
                if(m==null)"Evaluation unavailable" else {val n=m.groupValues[2].toInt()
                    if(m.groupValues[1]=="mate")"Mate in $n" else "Evaluation: ${"%.2f".format(n/100.0)} pawns"}}?:"Evaluation unavailable"
            val pv=info?.substringAfter(" pv ","not available")?:"not available"
            "Stockfish analysis complete\n\n$score\n$best\n\nPrincipal variation:\n$pv"
        }finally{runCatching{send("quit")};runCatching{engine?.destroy()};engine=null;writer=null;reader=null}
    }
    private fun installEngine():File{
        val f=File(filesDir,"stockfish");if(f.exists()&&f.canExecute())return f
        assets.open("engine/stockfish").use{i->f.outputStream().use{i.copyTo(it)}}
        if(!f.setExecutable(true,true))throw IllegalStateException("Cannot set executable")
        return f
    }
    override fun onDestroy(){runCatching{engine?.destroy()};worker.shutdownNow();super.onDestroy()}
}
