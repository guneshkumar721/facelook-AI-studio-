package com.example.data.local

import androidx.room.Entity
import androidx.room.ForeignKey
import androidx.room.Index
import androidx.room.PrimaryKey

@Entity(tableName = "projects")
data class ProjectEntity(
    @PrimaryKey val id: String,
    val title: String,
    val prompt: String,
    val mode: String,
    val targetMinutes: Int,
    val sceneDurationSec: Int,
    val resolutionLabel: String,
    val aspectRatioLabel: String,
    val visualStyle: String,
    val voiceLanguage: String,
    val musicMood: String,
    val referenceImageUri: String?,
    val characterBible: String,
    val status: String,
    val completedScenes: Int,
    val totalScenes: Int,
    val finalMp4Path: String?,
    val srtPath: String?,
    val voiceAudioPath: String?,
    val errorMessage: String?,
    val fps: Int = 24,
    val colorGrade: String = "teal_orange",
    val ambientSound: String = "mountain_wind",
    val qcReportJson: String? = null,
    val nativeResolution: String = "",
    val upscaledResolution: String = "",
    val finalEncodedResolution: String = "",
    val workerJobId: String? = null,
    val createdAt: Long,
    val updatedAt: Long
)

@Entity(
    tableName = "scenes",
    foreignKeys = [
        ForeignKey(
            entity = ProjectEntity::class,
            parentColumns = ["id"],
            childColumns = ["projectId"],
            onDelete = ForeignKey.CASCADE
        )
    ],
    indices = [Index("projectId")]
)
data class SceneEntity(
    @PrimaryKey val id: String,
    val projectId: String,
    val sceneIndex: Int,
    val title: String,
    val visualPrompt: String,
    val continuityAnchor: String,
    val cameraMotion: String,
    val transitionIn: String,
    val durationSec: Int,
    val subtitleText: String,
    val status: String,
    val retryCount: Int,
    val clipPath: String?,
    val lastError: String?
)

@Entity(
    tableName = "generation_jobs",
    foreignKeys = [
        ForeignKey(
            entity = ProjectEntity::class,
            parentColumns = ["id"],
            childColumns = ["projectId"],
            onDelete = ForeignKey.CASCADE
        )
    ],
    indices = [Index("projectId")]
)
data class GenerationJobEntity(
    @PrimaryKey val id: String,
    val projectId: String,
    val jobType: String, // "scene_synth" | "voice_synth" | "mp4_render" | "worker_dispatch"
    val computeTarget: String,
    val status: String, // "queued" | "running" | "paused" | "completed" | "failed"
    val progress: Float,
    val logMessage: String,
    val createdAt: Long,
    val updatedAt: Long
)

@Entity(tableName = "model_versions")
data class ModelVersionEntity(
    @PrimaryKey val id: String,
    val name: String,
    val version: String,
    val architecture: String,
    val ownership: String,
    val licenseSpdx: String,
    val isTrained: Boolean,
    val trainingSteps: Int,
    val quantization: String,
    val sizeMb: Int,
    val status: String,
    val notes: String
)

@Entity(tableName = "training_jobs")
data class TrainingJobEntity(
    @PrimaryKey val id: String,
    val datasetName: String,
    val sampleCount: Int,
    val targetEpochs: Int,
    val completedEpochs: Int,
    val currentLoss: Double,
    val status: String,
    val targetModelVersion: String,
    val notes: String,
    val createdAt: Long
)
