package com.example

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import com.example.ui.FaceLookStudioRoot
import kotlinx.coroutines.flow.MutableStateFlow

data class PendingWorkerPairing(
    val workerUrl: String,
    val pairingCode: String
)

class MainActivity : ComponentActivity() {
    private val pendingPairing = MutableStateFlow<PendingWorkerPairing?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        handlePairingIntent(intent)
        enableEdgeToEdge()
        setContent {
            val pairReq by pendingPairing.collectAsState()
            FaceLookStudioRoot(
                pendingWorkerPairing = pairReq,
                onConsumePendingPairing = { pendingPairing.value = null }
            )
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handlePairingIntent(intent)
    }

    private fun handlePairingIntent(intent: Intent?) {
        val data: Uri = intent?.data ?: return
        if (data.scheme.equals("facelook", ignoreCase = true) &&
            data.host.equals("pair", ignoreCase = true)
        ) {
            val workerUrl = data.getQueryParameter("url")?.trim().orEmpty()
            val pairingCode = data.getQueryParameter("code")?.trim().orEmpty()
            if (workerUrl.isNotBlank() && pairingCode.isNotBlank()) {
                pendingPairing.value = PendingWorkerPairing(workerUrl, pairingCode)
            }
        }
    }
}
