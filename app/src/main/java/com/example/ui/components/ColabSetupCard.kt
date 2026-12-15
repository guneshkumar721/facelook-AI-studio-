package com.example.ui.components

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.OpenInNew
import androidx.compose.material.icons.filled.Download
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import com.example.ui.theme.CyanPulse
import com.example.ui.theme.EmeraldReady
import java.io.File

private const val COLAB_NOTEBOOK_ASSET = "FaceLook_Colab_GPU_Worker.ipynb"
private const val NOTEBOOK_MIME_TYPE = "application/octet-stream"

internal fun saveNotebookDirectToDownloads(context: Context): Result<String> = runCatching {
    val bytes = context.assets.open(COLAB_NOTEBOOK_ASSET).use { it.readBytes() }
    check(bytes.size > 10_000) { "Bundled notebook asset is incomplete (${bytes.size} bytes)" }

    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, COLAB_NOTEBOOK_ASSET)
            put(MediaStore.Downloads.MIME_TYPE, NOTEBOOK_MIME_TYPE)
            put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
            put(MediaStore.Downloads.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
            ?: throw IllegalStateException("MediaStore returned null URI")
        try {
            resolver.openOutputStream(uri)?.use { out ->
                out.write(bytes)
                out.flush()
            } ?: throw IllegalStateException("Cannot open Downloads output stream")
            val done = ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }
            resolver.update(uri, done, null, null)
            return@runCatching "Saved to Downloads/$COLAB_NOTEBOOK_ASSET (${bytes.size / 1024} KB)"
        } catch (t: Throwable) {
            runCatching { resolver.delete(uri, null, null) }
            throw t
        }
    } else {
        throw UnsupportedOperationException("Picker required below Android 10")
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ColabNotebookDownloadCard(
    modifier: Modifier = Modifier,
    compact: Boolean = false
) {
    val context = LocalContext.current
    var saveStatus by remember { mutableStateOf<String?>(null) }

    val saveLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument(NOTEBOOK_MIME_TYPE)
    ) { destUri: Uri? ->
        if (destUri != null) {
            val saved = runCatching {
                val bytes = context.assets.open(COLAB_NOTEBOOK_ASSET).use { it.readBytes() }
                check(bytes.size > 10_000) { "Notebook asset corrupted" }
                context.contentResolver.openOutputStream(destUri)?.use { output ->
                    output.write(bytes)
                    output.flush()
                } ?: throw IllegalStateException("Cannot write file")
                bytes.size
            }
            val msg = if (saved.isSuccess) {
                "Saved $COLAB_NOTEBOOK_ASSET (${saved.getOrThrow() / 1024} KB)! Open colab.research.google.com and upload it."
            } else {
                "Could not save notebook: ${saved.exceptionOrNull()?.message}"
            }
            saveStatus = msg
            Toast.makeText(context, msg, Toast.LENGTH_LONG).show()
        }
    }

    fun downloadOneTap() {
        val direct = saveNotebookDirectToDownloads(context)
        if (direct.isSuccess) {
            val msg = "${direct.getOrThrow()}. Now tap 'Open Google Colab' and upload it from Downloads."
            saveStatus = msg
            Toast.makeText(context, msg, Toast.LENGTH_LONG).show()
        } else {
            saveLauncher.launch(COLAB_NOTEBOOK_ASSET)
        }
    }

    fun shareNotebook() {
        val res = runCatching {
            val cacheFile = File(context.cacheDir, COLAB_NOTEBOOK_ASSET)
            context.assets.open(COLAB_NOTEBOOK_ASSET).use { input ->
                cacheFile.outputStream().use { output -> input.copyTo(output) }
            }
            check(cacheFile.exists() && cacheFile.length() > 10_000L) { "Notebook cache write failed" }
            val uri = FileProvider.getUriForFile(
                context,
                "${context.packageName}.fileprovider",
                cacheFile
            )
            val intent = Intent(Intent.ACTION_SEND).apply {
                type = NOTEBOOK_MIME_TYPE
                putExtra(Intent.EXTRA_STREAM, uri)
                putExtra(Intent.EXTRA_SUBJECT, COLAB_NOTEBOOK_ASSET)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            context.startActivity(Intent.createChooser(intent, "Send Colab Notebook to Drive / Files"))
        }
        if (res.isFailure) {
            val msg = "Share error: ${res.exceptionOrNull()?.message}"
            saveStatus = msg
            Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
        }
    }

    fun openColabWebsite() {
        runCatching {
            val intent = Intent(Intent.ACTION_VIEW, Uri.parse("https://colab.research.google.com/"))
            context.startActivity(intent)
        }
    }

    Card(
        modifier = modifier
            .fillMaxWidth()
            .testTag("colab_notebook_download_card"),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        border = BorderStroke(1.dp, CyanPulse.copy(alpha = 0.55f))
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            FlowRow(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Text("1-Tap Colab GPU Setup", style = MaterialTheme.typography.titleMedium)
                StudioBadge(text = "NO CODING", accentColor = EmeraldReady)
            }
            Text(
                text = if (compact) {
                    "Download $COLAB_NOTEBOOK_ASSET, upload on colab.research.google.com (or Kaggle Free T4 x2) with T4 GPU + NGROK_AUTHTOKEN secret, run Step 5 (2s proof) & Step 6, then pair in Engine Lab. Re-run Step 6 if session expires."
                } else {
                    "Everything is packed inside one file ($COLAB_NOTEBOOK_ASSET) using Ngrok HTTPS:\n" +
                        "1. Tap 'Save .ipynb' below and upload to colab.research.google.com (if Colab hits GPU quota limits, upload to Kaggle Notebooks with Free T4 x2 GPU — 30 hrs/week).\n" +
                        "2. Colab Menu (☰) → Runtime → Change runtime type → T4 GPU → Save.\n" +
                        "3. Key icon (Secrets) → add NGROK_AUTHTOKEN (plus optional NGROK_DOMAIN & FL_WORKER_TOKEN) → enable Notebook access.\n" +
                        "4. Tap Runtime → Run all (Step 5 creates an exact 2-second real human-actor proof MP4 first).\n" +
                        "5. In Step 6, tap '1-Tap Auto-Pair in FaceLook App' or enter the Ngrok base URL + 5-min Pairing Code above. Re-run Step 6 whenever a free session disconnects."
                },
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            if (!saveStatus.isNullOrBlank()) {
                Text(
                    text = saveStatus!!,
                    style = MaterialTheme.typography.bodySmall,
                    color = EmeraldReady,
                    modifier = Modifier.testTag("colab_notebook_save_status")
                )
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Button(
                    onClick = ::downloadOneTap,
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp),
                    modifier = Modifier
                        .weight(1f)
                        .heightIn(min = 48.dp)
                        .testTag("download_colab_ipynb_btn")
                ) {
                    Icon(Icons.Default.Download, contentDescription = "Download Colab notebook", modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Save .ipynb", maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
                }
                OutlinedButton(
                    onClick = ::shareNotebook,
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp),
                    modifier = Modifier
                        .weight(1f)
                        .heightIn(min = 48.dp)
                        .testTag("share_colab_ipynb_btn")
                ) {
                    Icon(Icons.Default.Share, contentDescription = "Share Colab notebook", modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Share .ipynb", maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
                }
            }
            OutlinedButton(
                onClick = ::openColabWebsite,
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(min = 48.dp)
                    .testTag("open_google_colab_btn")
            ) {
                Icon(Icons.AutoMirrored.Filled.OpenInNew, contentDescription = "Open Google Colab", modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text("Open Google Colab", maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
            }
        }
    }
}
