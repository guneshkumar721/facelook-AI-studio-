package com.example.data.preferences

import android.content.Context
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.example.data.model.ComputeAdapterType
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

private val Context.studioDataStore by preferencesDataStore(name = "facelook_studio_prefs")

data class StudioSettings(
    val workerBaseUrl: String = "",
    val workerToken: String = "",
    val preferredComputeAdapter: ComputeAdapterType = ComputeAdapterType.ON_DEVICE_TINY,
    val darkTheme: Boolean = true,
    val autoComputeEnabled: Boolean = true,
    val safeModeEnabled: Boolean = false
)

class StudioSettingsRepository(private val context: Context) {
    private object Keys {
        val WORKER_URL = stringPreferencesKey("worker_base_url")
        val WORKER_TOKEN = stringPreferencesKey("worker_token")
        val COMPUTE_ADAPTER = stringPreferencesKey("compute_adapter")
        val DARK_THEME = booleanPreferencesKey("dark_theme")
        val AUTO_COMPUTE_ENABLED = booleanPreferencesKey("auto_compute_enabled")
        val SAFE_MODE_ENABLED = booleanPreferencesKey("safe_mode_enabled")
    }

    val settingsFlow: Flow<StudioSettings> = context.studioDataStore.data.map { prefs ->
        StudioSettings(
            workerBaseUrl = prefs[Keys.WORKER_URL] ?: "",
            workerToken = prefs[Keys.WORKER_TOKEN] ?: "",
            preferredComputeAdapter = ComputeAdapterType.fromId(
                prefs[Keys.COMPUTE_ADAPTER] ?: ComputeAdapterType.ON_DEVICE_TINY.id
            ),
            darkTheme = prefs[Keys.DARK_THEME] ?: true,
            autoComputeEnabled = prefs[Keys.AUTO_COMPUTE_ENABLED] ?: true,
            safeModeEnabled = prefs[Keys.SAFE_MODE_ENABLED] ?: false
        )
    }

    suspend fun updateWorkerConfig(url: String, token: String) {
        context.studioDataStore.edit { prefs ->
            prefs[Keys.WORKER_URL] = url.trim().trimEnd('/')
            prefs[Keys.WORKER_TOKEN] = token.trim()
        }
    }

    suspend fun setComputeAdapter(adapter: ComputeAdapterType) {
        context.studioDataStore.edit { prefs ->
            prefs[Keys.COMPUTE_ADAPTER] = adapter.id
        }
    }

    suspend fun setDarkTheme(enabled: Boolean) {
        context.studioDataStore.edit { prefs ->
            prefs[Keys.DARK_THEME] = enabled
        }
    }

    suspend fun setAutoComputeEnabled(enabled: Boolean) {
        context.studioDataStore.edit { prefs ->
            prefs[Keys.AUTO_COMPUTE_ENABLED] = enabled
        }
    }

    suspend fun setSafeModeEnabled(enabled: Boolean) {
        context.studioDataStore.edit { prefs ->
            prefs[Keys.SAFE_MODE_ENABLED] = enabled
        }
    }
}
