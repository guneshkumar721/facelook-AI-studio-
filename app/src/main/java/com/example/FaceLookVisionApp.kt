package com.example

import android.app.Application
import com.example.data.local.FaceLookDatabase
import com.example.data.preferences.StudioSettingsRepository
import com.example.data.repository.VisionRepository
import com.example.engine.FlRenderEngine
import com.example.engine.FlSceneIntelligence
import com.example.engine.FlVisionCore
import com.example.engine.FlVoiceAndSubtitleEngine
import com.example.engine.compute.MobileComputeEngine

class FaceLookVisionApp : Application() {
    lateinit var database: FaceLookDatabase
        private set
    lateinit var settingsRepository: StudioSettingsRepository
        private set
    lateinit var mobileComputeEngine: MobileComputeEngine
        private set
    lateinit var visionCore: FlVisionCore
        private set
    lateinit var sceneIntelligence: FlSceneIntelligence
        private set
    lateinit var voiceEngine: FlVoiceAndSubtitleEngine
        private set
    lateinit var renderEngine: FlRenderEngine
        private set
    lateinit var repository: VisionRepository
        private set

    override fun onCreate() {
        super.onCreate()
        database = FaceLookDatabase.getInstance(this)
        settingsRepository = StudioSettingsRepository(this)
        mobileComputeEngine = MobileComputeEngine(this, settingsRepository).apply {
            initializeAtStartupAsync()
        }
        visionCore = FlVisionCore(this)
        sceneIntelligence = FlSceneIntelligence()
        voiceEngine = FlVoiceAndSubtitleEngine(this)
        renderEngine = FlRenderEngine(this)
        repository = VisionRepository(
            context = this,
            db = database,
            settings = settingsRepository,
            visionCore = visionCore,
            sceneIntelligence = sceneIntelligence,
            voiceEngine = voiceEngine,
            renderEngine = renderEngine
        )
    }
}
