package com.example.data.local

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase
import androidx.room.migration.Migration
import androidx.sqlite.db.SupportSQLiteDatabase
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch

@Database(
    entities = [
        ProjectEntity::class,
        SceneEntity::class,
        GenerationJobEntity::class,
        ModelVersionEntity::class,
        TrainingJobEntity::class
    ],
    version = 3,
    exportSchema = false
)
abstract class FaceLookDatabase : RoomDatabase() {
    abstract fun projectDao(): ProjectDao
    abstract fun sceneDao(): SceneDao
    abstract fun generationJobDao(): GenerationJobDao
    abstract fun modelRegistryDao(): ModelRegistryDao
    abstract fun trainingJobDao(): TrainingJobDao

    companion object {
        @Volatile
        private var INSTANCE: FaceLookDatabase? = null

        val MIGRATION_1_2 = object : Migration(1, 2) {
            override fun migrate(db: SupportSQLiteDatabase) {
                db.execSQL("ALTER TABLE projects ADD COLUMN fps INTEGER NOT NULL DEFAULT 24")
                db.execSQL("ALTER TABLE projects ADD COLUMN colorGrade TEXT NOT NULL DEFAULT 'teal_orange'")
                db.execSQL("ALTER TABLE projects ADD COLUMN ambientSound TEXT NOT NULL DEFAULT 'mountain_wind'")
                db.execSQL("ALTER TABLE projects ADD COLUMN qcReportJson TEXT")
            }
        }

        val MIGRATION_2_3 = object : Migration(2, 3) {
            override fun migrate(db: SupportSQLiteDatabase) {
                db.execSQL("ALTER TABLE projects ADD COLUMN nativeResolution TEXT NOT NULL DEFAULT ''")
                db.execSQL("ALTER TABLE projects ADD COLUMN upscaledResolution TEXT NOT NULL DEFAULT ''")
                db.execSQL("ALTER TABLE projects ADD COLUMN finalEncodedResolution TEXT NOT NULL DEFAULT ''")
                db.execSQL("ALTER TABLE projects ADD COLUMN workerJobId TEXT")
            }
        }

        fun getInstance(context: Context): FaceLookDatabase {
            return INSTANCE ?: synchronized(this) {
                val instance = Room.databaseBuilder(
                    context.applicationContext,
                    FaceLookDatabase::class.java,
                    "facelook_vision.db"
                )
                    .addMigrations(MIGRATION_1_2, MIGRATION_2_3)
                    .addCallback(SeedCallback())
                    .build()
                INSTANCE = instance
                instance
            }
        }

        private class SeedCallback : Callback() {
            override fun onCreate(db: SupportSQLiteDatabase) {
                super.onCreate(db)
                INSTANCE?.let { database ->
                    CoroutineScope(Dispatchers.IO).launch {
                        seedInitialModels(database.modelRegistryDao())
                    }
                }
            }
        }

        suspend fun seedInitialModels(dao: ModelRegistryDao) {
            if (dao.countModels() > 0) return
            dao.upsertAll(
                listOf(
                    ModelVersionEntity(
                        id = "fl-micronet-1.0",
                        name = "FL-MicroNet 1.0 (Learned CPU)",
                        version = "1.0.0",
                        architecture = "Spacetime Residual Neural Video Field (Trained)",
                        ownership = "FaceLook Owned",
                        licenseSpdx = "Apache-2.0",
                        isTrained = true,
                        trainingSteps = 672,
                        quantization = "FP32",
                        sizeMb = 1,
                        status = "Trained Checkpoint Ready (Worker)",
                        notes = "Gradient-trained on CPU video dataset (14 epochs, loss 0.1088 -> 0.0200). Runs via self-hosted FL-Vision worker."
                    ),
                    ModelVersionEntity(
                        id = "fl-tiny-synth-1.0",
                        name = "FL-Tiny Structural Synth",
                        version = "1.0.0",
                        architecture = "On-Device Deterministic Canvas + MediaCodec H.264",
                        ownership = "FaceLook Owned",
                        licenseSpdx = "Apache-2.0",
                        isTrained = true,
                        trainingSteps = 0,
                        quantization = "Native FP32",
                        sizeMb = 1,
                        status = "Active (On-Device Baseline)",
                        notes = "Structural baseline synthesizer for on-device MP4 pipeline testing only (not a learned neural generator)."
                    ),
                    ModelVersionEntity(
                        id = "fl-dit-1.0",
                        name = "FL-DiT 1.0 Video Diffusion",
                        version = "1.0.0-alpha",
                        architecture = "Factorized Spatio-Temporal DiT (8 blocks, 512d)",
                        ownership = "FaceLook Owned",
                        licenseSpdx = "Apache-2.0",
                        isTrained = false,
                        trainingSteps = 0,
                        quantization = "FP16 / INT8 Ready",
                        sizeMb = 148,
                        status = "Untrained (Requires PyTorch GPU)",
                        notes = "Original FaceLook PyTorch architecture in fl_vision_engine/. Requires PyTorch + CUDA host for training."
                    ),
                    ModelVersionEntity(
                        id = "fl-3dvae-1.0",
                        name = "FL-3DVAE Video Latent Codec",
                        version = "1.0.0-alpha",
                        architecture = "Causal 3D Conv Autoencoder (4x8x8 compression)",
                        ownership = "FaceLook Owned",
                        licenseSpdx = "Apache-2.0",
                        isTrained = false,
                        trainingSteps = 0,
                        quantization = "FP16",
                        sizeMb = 64,
                        status = "Untrained (Requires PyTorch GPU)",
                        notes = "Encodes/decodes spatio-temporal video latents without future-frame leakage."
                    ),
                    ModelVersionEntity(
                        id = "fl-voice-tts-1.0",
                        name = "FL-Audio & Voice Engine",
                        version = "1.0.0",
                        architecture = "Phase-Continuous Multi-Track Audio + TTS + PCM WAV Sync",
                        ownership = "FaceLook Owned",
                        licenseSpdx = "Apache-2.0",
                        isTrained = true,
                        trainingSteps = 0,
                        quantization = "System Native",
                        sizeMb = 0,
                        status = "Active (Phase-Continuous Audio)",
                        notes = "Generates phase-continuous dialogue cadence, environmental ambience, SFX, and musical score across windows."
                    ),
                    ModelVersionEntity(
                        id = "fl-longcontext-1.0",
                        name = "FL-LongContext & World Memory",
                        version = "1.0.0",
                        architecture = "Sliding Narrative Context + Persistent Environment/Palette Memory",
                        ownership = "FaceLook Owned",
                        licenseSpdx = "Apache-2.0",
                        isTrained = true,
                        trainingSteps = 0,
                        quantization = "Deterministic Engine",
                        sizeMb = 0,
                        status = "Active (Up to 180 Min / 3 Hr)",
                        notes = "Parses single long prompt into windows while anchoring characters, lighting, objects, and palette."
                    ),
                    ModelVersionEntity(
                        id = "fl-continuity-motion-1.0",
                        name = "FL-TemporalNet, SpatialNet & Continuity",
                        version = "1.0.0",
                        architecture = "Causal Temporal Smoothing + Spatial Depth Filter + Window Boundary Bridge",
                        ownership = "FaceLook Owned",
                        licenseSpdx = "Apache-2.0",
                        isTrained = true,
                        trainingSteps = 0,
                        quantization = "FP32 / PyTorch Ready",
                        sizeMb = 4,
                        status = "Active (CPU + GPU Modular)",
                        notes = "Reduces frame flicker, bridges window tails, and plans C1-continuous camera trajectories."
                    )
                )
            )
        }
    }
}
