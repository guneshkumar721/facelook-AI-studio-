package com.example.engine

import com.example.data.local.SceneEntity
import com.example.data.model.CameraMotionPreset
import com.example.data.model.VoiceLanguage
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest
import java.util.Locale
import kotlin.math.abs

/**
 * FL-Director Engine:
 * On-device Story Understanding, AI Casting, Persistent Character Identity,
 * Screenplay & Dialogue Authoring, Acting/Pose Choreography, and Camera Blocking.
 *
 * Clearly distinguished from GPU neural video diffusion (FL-DiT 1.0): this drives
 * deterministic multi-character screenplay direction for FaceLook's 2.5D Character Cinema
 * renderer and audio voice mixer.
 */
object FlDirectorEngine {

    enum class CastRole(val label: String) {
        HERO("Hero"),
        HEROINE("Heroine"),
        SUPPORTING("Supporting")
    }

    enum class Gender { MALE, FEMALE }

    enum class HairStyle {
        SHORT_PARTED,
        SWEPT_WAVY,
        LONG_FLOWING,
        BRAID_DUPATTA,
        NEAT_CROP
    }

    enum class OutfitStyle {
        SHERWANI_JACKET,
        DENIM_COAT,
        FLOWING_ANARKALI,
        TRENCH_SCARF
    }

    enum class ActorEmotion(val label: String) {
        NEUTRAL("Calm"),
        LOVING("Loving"),
        SORROW("Sorrowful"),
        HOPEFUL("Hopeful"),
        DETERMINED("Determined"),
        SURPRISED("Surprised"),
        SMILING("Warm Smile");

        companion object {
            fun fromName(raw: String): ActorEmotion =
                entries.firstOrNull { it.name.equals(raw, ignoreCase = true) } ?: NEUTRAL
        }
    }

    enum class ActorPose(val label: String) {
        STANDING_POISE("Standing"),
        WALKING("Walking"),
        GESTURING_TALK("Expressive Gesture"),
        REACHING_HAND("Reaching Out"),
        HAND_ON_HEART("Hand on Heart"),
        EMBRACING_CLOSE("Close Together"),
        LOOKING_BACK("Glancing Back");

        companion object {
            fun fromName(raw: String): ActorPose =
                entries.firstOrNull { it.name.equals(raw, ignoreCase = true) } ?: STANDING_POISE
        }
    }

    enum class LocationType(val label: String) {
        ROOFTOP_TERRACE("Moonlit Rooftop Terrace"),
        RAIN_STREET("Lantern-Lit Rainy Street"),
        PALACE_COURTYARD("Heritage Courtyard Arches"),
        MOUNTAIN_VALLEY("Golden Valley Overlook"),
        LANTERN_CAFE("Warm Evening Courtyard Cafe"),
        CYBER_AVENUE("Neon Rain Boulevard");

        companion object {
            fun fromName(raw: String): LocationType =
                entries.firstOrNull { it.name.equals(raw, ignoreCase = true) } ?: ROOFTOP_TERRACE
        }
    }

    enum class TimeOfDay { DAWN, GOLDEN_HOUR, TWILIGHT, MOONLIGHT, RAIN_NIGHT }

    enum class WeatherEffect { CLEAR, RAIN, PETALS, FIREFLIES, MIST }

    enum class ShotFraming(val label: String) {
        WIDE_ESTABLISHING("Wide Establishing"),
        TWO_SHOT_MEDIUM("Medium Two-Shot"),
        CLOSE_UP_HERO("Hero Close-Up"),
        CLOSE_UP_HEROINE("Heroine Close-Up"),
        OVER_THE_SHOULDER("Over-The-Shoulder"),
        TRACKING_WALK("Tracking Shot"),
        LOW_ANGLE_HEROIC("Dramatic Low Angle");

        companion object {
            fun fromName(raw: String): ShotFraming =
                entries.firstOrNull { it.name.equals(raw, ignoreCase = true) } ?: TWO_SHOT_MEDIUM
        }
    }

    data class CastMember(
        val id: String,
        val name: String,
        val role: CastRole,
        val gender: Gender,
        val ageYears: Int,
        val hairStyle: HairStyle,
        val outfitStyle: OutfitStyle,
        val skinColor: Int,
        val hairColor: Int,
        val eyeColor: Int,
        val primaryOutfitColor: Int,
        val secondaryOutfitColor: Int,
        val accentClothColor: Int,
        val voicePitch: Float,
        val voiceRate: Float,
        val formantBaseHz: Float
    )

    data class ActorPerformance(
        val characterId: String,
        val emotion: ActorEmotion,
        val pose: ActorPose,
        val stageX: Float,
        val facingDirection: Int // +1 = looking right, -1 = looking left, 0 = toward camera
    )

    data class DialogueTurn(
        val speakerId: String,
        val speakerName: String,
        val text: String,
        val startSec: Float,
        val endSec: Float,
        val emotion: ActorEmotion
    )

    data class SceneDirection(
        val sceneIndex: Int,
        val beatTitle: String,
        val actionSummary: String,
        val location: LocationType,
        val timeOfDay: TimeOfDay,
        val weather: WeatherEffect,
        val shotFraming: ShotFraming,
        val cameraMotionId: String,
        val transitionIn: String,
        val durationSec: Int,
        val performances: List<ActorPerformance>,
        val dialogues: List<DialogueTurn>,
        val musicIntensity: Float,
        val sfxCue: String
    ) {
        fun fullSubtitleLine(): String {
            if (dialogues.isEmpty()) return actionSummary
            return dialogues.joinToString(" | ") { "${it.speakerName}: \"${it.text}\"" }
        }
    }

    data class DirectorScreenplay(
        val anchor: String,
        val title: String,
        val prompt: String,
        val genre: String,
        val logline: String,
        val languageCode: String,
        val visualStyle: String,
        val cast: List<CastMember>,
        val scenes: List<SceneDirection>
    ) {
        fun characterBibleSummary(): String {
            val castDesc = cast.joinToString(" | ") {
                "${it.name} (${it.role.label}, age ${it.ageYears}, pitch=${String.format(Locale.US, "%.2f", it.voicePitch)}x)"
            }
            return "[ANCHOR:$anchor] Genre=$genre | Style=$visualStyle | Cast: $castDesc"
        }
    }

    fun directFilm(
        title: String,
        prompt: String,
        sceneCount: Int,
        sceneDurations: List<Int>,
        visualStyle: String,
        voiceLanguage: VoiceLanguage,
        preferredCamera: CameraMotionPreset? = null
    ): DirectorScreenplay {
        val cleanPrompt = prompt.trim().replace(Regex("\\s+"), " ")
        val cleanTitle = title.trim().ifBlank { cleanPrompt.take(40) }
        val combined = "$cleanTitle $cleanPrompt".lowercase(Locale.US)
        val anchor = sha256("$cleanTitle|$cleanPrompt|$visualStyle").take(8)

        val isSouthAsianTheme = detectSouthAsianTheme(combined)
        val genre = detectGenre(combined)
        val cast = buildCast(cleanTitle, cleanPrompt, isSouthAsianTheme, anchor)
        val hero = cast[0]
        val heroine = cast[1]
        val supporting = cast[2]

        val rawClauses = cleanPrompt
            .split(Regex("[.!?\\n]+"))
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .ifEmpty { listOf(cleanTitle.ifBlank { cleanPrompt }) }

        val styleCyber = visualStyle.contains("Cyber", ignoreCase = true)
        val styleAnime = visualStyle.contains("Anime", ignoreCase = true)
        val baseLocA = when {
            styleCyber -> LocationType.CYBER_AVENUE
            combined.contains("mountain") || combined.contains("pahad") || combined.contains("valley") -> LocationType.MOUNTAIN_VALLEY
            combined.contains("rain") || combined.contains("baarish") || combined.contains("barish") -> LocationType.RAIN_STREET
            combined.contains("cafe") -> LocationType.LANTERN_CAFE
            isSouthAsianTheme || genre == "Romantic Drama" -> LocationType.ROOFTOP_TERRACE
            else -> LocationType.PALACE_COURTYARD
        }
        val baseLocB = when (baseLocA) {
            LocationType.ROOFTOP_TERRACE -> LocationType.PALACE_COURTYARD
            LocationType.PALACE_COURTYARD -> LocationType.ROOFTOP_TERRACE
            LocationType.RAIN_STREET -> LocationType.LANTERN_CAFE
            LocationType.MOUNTAIN_VALLEY -> LocationType.PALACE_COURTYARD
            LocationType.LANTERN_CAFE -> LocationType.RAIN_STREET
            LocationType.CYBER_AVENUE -> LocationType.ROOFTOP_TERRACE
        }

        val effectiveCount = sceneCount.coerceAtLeast(1)
        val beats = buildStoryBeats(
            hero = hero,
            heroine = heroine,
            supporting = supporting,
            genre = genre,
            title = cleanTitle,
            prompt = cleanPrompt,
            clauses = rawClauses,
            isSouthAsian = isSouthAsianTheme,
            voiceLanguage = voiceLanguage,
            sceneCount = effectiveCount
        )

        val transitions = listOf("dip_to_black", "crossfade", "cut", "crossfade")
        val scenes = (0 until effectiveCount).map { idx ->
            val dur = sceneDurations.getOrElse(idx) { 12 }.coerceIn(4, 20)
            val beat = beats[idx]
            val loc = if (idx % 3 == 1 && !styleCyber) baseLocB else baseLocA
            val weather = when {
                beat.preferRain || loc == LocationType.RAIN_STREET || loc == LocationType.CYBER_AVENUE -> WeatherEffect.RAIN
                styleAnime || beat.emotionHeroine == ActorEmotion.LOVING -> WeatherEffect.PETALS
                loc == LocationType.MOUNTAIN_VALLEY -> WeatherEffect.MIST
                else -> WeatherEffect.FIREFLIES
            }
            val camPreset = preferredCamera ?: CameraMotionPreset.fromId(beat.cameraMotionId)
            val dialogues = buildTimedDialogues(
                turns = beat.rawLines,
                sceneDurationSec = dur.toFloat()
            )
            SceneDirection(
                sceneIndex = idx,
                beatTitle = beat.beatTitle,
                actionSummary = beat.actionSummary,
                location = loc,
                timeOfDay = beat.timeOfDay,
                weather = weather,
                shotFraming = beat.shotFraming,
                cameraMotionId = camPreset.id,
                transitionIn = if (idx == 0) "dip_to_black" else transitions[idx % transitions.size],
                durationSec = dur,
                performances = beat.performances,
                dialogues = dialogues,
                musicIntensity = beat.musicIntensity,
                sfxCue = beat.sfxCue
            )
        }

        val logline = "${hero.name} and ${heroine.name} navigate love, distance, and devotion in a $genre story inspired by \"$cleanTitle\"."
        return DirectorScreenplay(
            anchor = anchor,
            title = cleanTitle,
            prompt = cleanPrompt,
            genre = genre,
            logline = logline,
            languageCode = voiceLanguage.code,
            visualStyle = visualStyle,
            cast = cast,
            scenes = scenes
        )
    }

    fun saveScreenplay(projectDir: File, screenplay: DirectorScreenplay): File {
        projectDir.mkdirs()
        val file = File(projectDir, "director_script.json")
        val root = JSONObject().apply {
            put("anchor", screenplay.anchor)
            put("title", screenplay.title)
            put("prompt", screenplay.prompt)
            put("genre", screenplay.genre)
            put("logline", screenplay.logline)
            put("languageCode", screenplay.languageCode)
            put("visualStyle", screenplay.visualStyle)
            put("cast", JSONArray().apply {
                screenplay.cast.forEach { c ->
                    put(JSONObject().apply {
                        put("id", c.id)
                        put("name", c.name)
                        put("role", c.role.name)
                        put("gender", c.gender.name)
                        put("ageYears", c.ageYears)
                        put("hairStyle", c.hairStyle.name)
                        put("outfitStyle", c.outfitStyle.name)
                        put("skinColor", c.skinColor)
                        put("hairColor", c.hairColor)
                        put("eyeColor", c.eyeColor)
                        put("primaryOutfitColor", c.primaryOutfitColor)
                        put("secondaryOutfitColor", c.secondaryOutfitColor)
                        put("accentClothColor", c.accentClothColor)
                        put("voicePitch", c.voicePitch.toDouble())
                        put("voiceRate", c.voiceRate.toDouble())
                        put("formantBaseHz", c.formantBaseHz.toDouble())
                    })
                }
            })
            put("scenes", JSONArray().apply {
                screenplay.scenes.forEach { sc ->
                    put(JSONObject().apply {
                        put("sceneIndex", sc.sceneIndex)
                        put("beatTitle", sc.beatTitle)
                        put("actionSummary", sc.actionSummary)
                        put("location", sc.location.name)
                        put("timeOfDay", sc.timeOfDay.name)
                        put("weather", sc.weather.name)
                        put("shotFraming", sc.shotFraming.name)
                        put("cameraMotionId", sc.cameraMotionId)
                        put("transitionIn", sc.transitionIn)
                        put("durationSec", sc.durationSec)
                        put("musicIntensity", sc.musicIntensity.toDouble())
                        put("sfxCue", sc.sfxCue)
                        put("performances", JSONArray().apply {
                            sc.performances.forEach { p ->
                                put(JSONObject().apply {
                                    put("characterId", p.characterId)
                                    put("emotion", p.emotion.name)
                                    put("pose", p.pose.name)
                                    put("stageX", p.stageX.toDouble())
                                    put("facingDirection", p.facingDirection)
                                })
                            }
                        })
                        put("dialogues", JSONArray().apply {
                            sc.dialogues.forEach { d ->
                                put(JSONObject().apply {
                                    put("speakerId", d.speakerId)
                                    put("speakerName", d.speakerName)
                                    put("text", d.text)
                                    put("startSec", d.startSec.toDouble())
                                    put("endSec", d.endSec.toDouble())
                                    put("emotion", d.emotion.name)
                                })
                            }
                        })
                    })
                }
            })
        }
        file.writeText(root.toString(2), Charsets.UTF_8)
        return file
    }

    fun loadScreenplay(projectDir: File): DirectorScreenplay? {
        val file = File(projectDir, "director_script.json")
        if (!file.exists() || file.length() < 16L) return null
        return runCatching {
            val root = JSONObject(file.readText(Charsets.UTF_8))
            val castArr = root.getJSONArray("cast")
            val cast = (0 until castArr.length()).map { idx ->
                val c = castArr.getJSONObject(idx)
                CastMember(
                    id = c.getString("id"),
                    name = c.getString("name"),
                    role = CastRole.valueOf(c.getString("role")),
                    gender = Gender.valueOf(c.getString("gender")),
                    ageYears = c.getInt("ageYears"),
                    hairStyle = HairStyle.valueOf(c.getString("hairStyle")),
                    outfitStyle = OutfitStyle.valueOf(c.getString("outfitStyle")),
                    skinColor = c.getInt("skinColor"),
                    hairColor = c.getInt("hairColor"),
                    eyeColor = c.getInt("eyeColor"),
                    primaryOutfitColor = c.getInt("primaryOutfitColor"),
                    secondaryOutfitColor = c.getInt("secondaryOutfitColor"),
                    accentClothColor = c.getInt("accentClothColor"),
                    voicePitch = c.getDouble("voicePitch").toFloat(),
                    voiceRate = c.getDouble("voiceRate").toFloat(),
                    formantBaseHz = c.getDouble("formantBaseHz").toFloat()
                )
            }
            val scArr = root.getJSONArray("scenes")
            val scenes = (0 until scArr.length()).map { idx ->
                val s = scArr.getJSONObject(idx)
                val perfArr = s.getJSONArray("performances")
                val perfs = (0 until perfArr.length()).map { pIdx ->
                    val p = perfArr.getJSONObject(pIdx)
                    ActorPerformance(
                        characterId = p.getString("characterId"),
                        emotion = ActorEmotion.fromName(p.getString("emotion")),
                        pose = ActorPose.fromName(p.getString("pose")),
                        stageX = p.getDouble("stageX").toFloat(),
                        facingDirection = p.getInt("facingDirection")
                    )
                }
                val dlgArr = s.getJSONArray("dialogues")
                val dlgs = (0 until dlgArr.length()).map { dIdx ->
                    val d = dlgArr.getJSONObject(dIdx)
                    DialogueTurn(
                        speakerId = d.getString("speakerId"),
                        speakerName = d.getString("speakerName"),
                        text = d.getString("text"),
                        startSec = d.getDouble("startSec").toFloat(),
                        endSec = d.getDouble("endSec").toFloat(),
                        emotion = ActorEmotion.fromName(d.getString("emotion"))
                    )
                }
                SceneDirection(
                    sceneIndex = s.getInt("sceneIndex"),
                    beatTitle = s.getString("beatTitle"),
                    actionSummary = s.getString("actionSummary"),
                    location = LocationType.fromName(s.getString("location")),
                    timeOfDay = TimeOfDay.valueOf(s.getString("timeOfDay")),
                    weather = WeatherEffect.valueOf(s.getString("weather")),
                    shotFraming = ShotFraming.fromName(s.getString("shotFraming")),
                    cameraMotionId = s.getString("cameraMotionId"),
                    transitionIn = s.getString("transitionIn"),
                    durationSec = s.getInt("durationSec"),
                    performances = perfs,
                    dialogues = dlgs,
                    musicIntensity = s.optDouble("musicIntensity", 0.6).toFloat(),
                    sfxCue = s.optString("sfxCue", "footsteps")
                )
            }
            DirectorScreenplay(
                anchor = root.getString("anchor"),
                title = root.getString("title"),
                prompt = root.getString("prompt"),
                genre = root.getString("genre"),
                logline = root.getString("logline"),
                languageCode = root.optString("languageCode", "en"),
                visualStyle = root.optString("visualStyle", "Cinematic Realism"),
                cast = cast,
                scenes = scenes
            )
        }.getOrNull()
    }

    /**
     * Reconstructs full character cast & scene direction on-the-fly if a caller invokes
     * FlRenderEngine directly with a SceneEntity and without a saved director_script.json.
     */
    fun fallbackDirectionForScene(scene: SceneEntity, visualStyle: String): Pair<List<CastMember>, SceneDirection> {
        val screenplay = directFilm(
            title = scene.title,
            prompt = "${scene.subtitleText}. ${scene.visualPrompt}",
            sceneCount = maxOf(5, scene.sceneIndex + 1),
            sceneDurations = List(maxOf(5, scene.sceneIndex + 1)) { scene.durationSec },
            visualStyle = visualStyle,
            voiceLanguage = VoiceLanguage.ENGLISH,
            preferredCamera = CameraMotionPreset.fromId(scene.cameraMotion)
        )
        val dir = screenplay.scenes.getOrElse(scene.sceneIndex) { screenplay.scenes.first() }
        return screenplay.cast to dir
    }

    private data class RawBeatPlan(
        val beatTitle: String,
        val actionSummary: String,
        val timeOfDay: TimeOfDay,
        val shotFraming: ShotFraming,
        val cameraMotionId: String,
        val preferRain: Boolean,
        val emotionHero: ActorEmotion,
        val emotionHeroine: ActorEmotion,
        val performances: List<ActorPerformance>,
        val rawLines: List<Triple<CastMember, String, ActorEmotion>>,
        val musicIntensity: Float,
        val sfxCue: String
    )

    private fun buildCast(
        title: String,
        prompt: String,
        southAsian: Boolean,
        anchor: String
    ): List<CastMember> {
        val nonNameWords = setOf(
            "Scene", "The", "And", "But", "When", "Where", "While", "Which", "Whose", "With", "Over",
            "Into", "From", "Under", "Above", "Before", "After", "Their", "There", "They", "Then",
            "This", "That", "These", "Those", "Some", "Many", "Every", "Each", "One", "Two", "Three",
            "Four", "Five", "Hero", "Heroine", "Style", "Camera", "Anchor", "Night", "Day", "Love",
            "Film", "Golden", "Rainy", "Warm", "Cold", "Dark", "City", "Rain", "Dawn", "Dusk", "Moon",
            "Sun", "Star", "Stars", "Mountains", "Ocean", "River", "Forest", "Lanterns", "Loyal",
            "Tum", "Tera", "Mera", "Meri", "Duniya", "Main", "Hum", "Yeh", "Woh", "Ishq", "Pyar",
            "Mohabbat", "Zindagi", "Kahani", "Dil", "Sub"
        )
        val namesFromPrompt = Regex("\\b([A-Z][a-z]{2,12})\\b")
            .findAll(prompt)
            .map { it.groupValues[1] }
            .filter { it !in nonNameWords }
            .distinct()
            .toList()

        val heroName = namesFromPrompt.getOrNull(0) ?: if (southAsian) "Aarav" else "Liam"
        val heroineName = namesFromPrompt.getOrNull(1) ?: if (southAsian) "Zoya" else "Maya"
        val suppName = namesFromPrompt.getOrNull(2) ?: if (southAsian) "Kabir" else "Devon"

        val shift = abs(anchor.hashCode()) % 3
        val heroSkin = if (southAsian) rgbInt(214, 166, 134) else rgbInt(232, 194, 168)
        val heroineSkin = if (southAsian) rgbInt(225, 179, 150) else rgbInt(238, 202, 180)
        val suppSkin = if (southAsian) rgbInt(202, 152, 120) else rgbInt(198, 154, 124)

        val heroCoat = when (shift) {
            0 -> rgbInt(34, 48, 78)
            1 -> rgbInt(46, 39, 64)
            else -> rgbInt(28, 56, 62)
        }
        val heroineCloth = when (shift) {
            0 -> rgbInt(190, 42, 74) // crimson silk
            1 -> rgbInt(22, 132, 118) // emerald jewel
            else -> rgbInt(176, 68, 132) // magenta rose
        }
        val heroineDupatta = when (shift) {
            0 -> rgbInt(245, 184, 72) // gold-trimmed shawl
            1 -> rgbInt(244, 114, 132)
            else -> rgbInt(248, 204, 112)
        }

        val hero = CastMember(
            id = "cast_hero",
            name = heroName,
            role = CastRole.HERO,
            gender = Gender.MALE,
            ageYears = 25,
            hairStyle = HairStyle.SWEPT_WAVY,
            outfitStyle = if (southAsian) OutfitStyle.SHERWANI_JACKET else OutfitStyle.DENIM_COAT,
            skinColor = heroSkin,
            hairColor = rgbInt(24, 20, 26),
            eyeColor = rgbInt(42, 32, 24),
            primaryOutfitColor = heroCoat,
            secondaryOutfitColor = rgbInt(226, 224, 218),
            accentClothColor = rgbInt(56, 189, 248),
            voicePitch = 0.85f,
            voiceRate = 0.96f,
            formantBaseHz = 118f
        )

        val heroine = CastMember(
            id = "cast_heroine",
            name = heroineName,
            role = CastRole.HEROINE,
            gender = Gender.FEMALE,
            ageYears = 23,
            hairStyle = HairStyle.LONG_FLOWING,
            outfitStyle = OutfitStyle.FLOWING_ANARKALI,
            skinColor = heroineSkin,
            hairColor = rgbInt(20, 16, 22),
            eyeColor = rgbInt(46, 28, 22),
            primaryOutfitColor = heroineCloth,
            secondaryOutfitColor = rgbInt(242, 226, 204),
            accentClothColor = heroineDupatta,
            voicePitch = 1.24f,
            voiceRate = 0.98f,
            formantBaseHz = 216f
        )

        val supporting = CastMember(
            id = "cast_supporting",
            name = suppName,
            role = CastRole.SUPPORTING,
            gender = Gender.MALE,
            ageYears = 30,
            hairStyle = HairStyle.NEAT_CROP,
            outfitStyle = OutfitStyle.TRENCH_SCARF,
            skinColor = suppSkin,
            hairColor = rgbInt(42, 38, 44),
            eyeColor = rgbInt(54, 46, 38),
            primaryOutfitColor = rgbInt(68, 76, 94),
            secondaryOutfitColor = rgbInt(188, 174, 152),
            accentClothColor = rgbInt(194, 120, 56),
            voicePitch = 0.96f,
            voiceRate = 0.93f,
            formantBaseHz = 144f
        )

        return listOf(hero, heroine, supporting)
    }

    private fun rgbInt(r: Int, g: Int, b: Int): Int =
        (0xFF shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)

    private fun buildStoryBeats(
        hero: CastMember,
        heroine: CastMember,
        supporting: CastMember,
        genre: String,
        title: String,
        prompt: String,
        clauses: List<String>,
        isSouthAsian: Boolean,
        voiceLanguage: VoiceLanguage,
        sceneCount: Int
    ): List<RawBeatPlan> {
        val isTumMeriDuniya = (title + " " + prompt).lowercase(Locale.US).contains("duniya")
        val useHinglishLines = isSouthAsian || voiceLanguage == VoiceLanguage.HINDI || voiceLanguage == VoiceLanguage.URDU || isTumMeriDuniya

        return (0 until sceneCount).map { idx ->
            val phase = idx.toFloat() / maxOf(1, sceneCount - 1).toFloat()
            val clause = clauses[idx % clauses.size]
            when {
                idx == 0 -> {
                    // Act 1 Opening: Wide establishing, hero arrives / gazes toward terrace/sky
                    val line1 = if (useHinglishLines) {
                        "Shaam dhal rahi hai... par dil mein abhi bhi sirf ek hi naam hai."
                    } else {
                        "The evening settles quietly, yet every thought leads back to you."
                    }
                    val line2 = if (useHinglishLines) {
                        "${heroine.name}, kya tumhe bhi yeh khamoshi sunai deti hai?"
                    } else {
                        "${heroine.name}, can you hear what words could never say?"
                    }
                    RawBeatPlan(
                        beatTitle = "Act I • Opening Longing",
                        actionSummary = "${hero.name} walks into the lantern-lit scene gazing toward the horizon, waiting for ${heroine.name}.",
                        timeOfDay = TimeOfDay.TWILIGHT,
                        shotFraming = ShotFraming.WIDE_ESTABLISHING,
                        cameraMotionId = CameraMotionPreset.WIDE_ANGLE.id,
                        preferRain = false,
                        emotionHero = ActorEmotion.HOPEFUL,
                        emotionHeroine = ActorEmotion.NEUTRAL,
                        performances = listOf(
                            ActorPerformance(hero.id, ActorEmotion.HOPEFUL, ActorPose.WALKING, 0.36f, 1),
                            ActorPerformance(heroine.id, ActorEmotion.NEUTRAL, ActorPose.LOOKING_BACK, 0.72f, -1)
                        ),
                        rawLines = listOf(
                            Triple(hero, line1, ActorEmotion.HOPEFUL),
                            Triple(hero, line2, ActorEmotion.LOVING)
                        ),
                        musicIntensity = 0.55f,
                        sfxCue = "footsteps_breeze"
                    )
                }

                phase < 0.45f -> {
                    // Act II Encounter: Heroine responds with vulnerability & conflict
                    val line1 = if (useHinglishLines) {
                        "Main har roz isi mod par rukti hoon, ${hero.name}. Dar lagta hai kahin yeh sapna toot na jaaye."
                    } else {
                        "I pause at this corner every evening, ${hero.name}. Distance weighs heavy on us."
                    }
                    val line2 = if (useHinglishLines) {
                        "Bheed mein sab hain, par bharosa sirf tum par hai."
                    } else {
                        "Even in a crowded world, my heart listens only for your voice."
                    }
                    RawBeatPlan(
                        beatTitle = "Act II • First Dialogue & Tension",
                        actionSummary = "${heroine.name} turns toward ${hero.name} under soft arch lights as breeze lifts her dupatta.",
                        timeOfDay = TimeOfDay.MOONLIGHT,
                        shotFraming = ShotFraming.TWO_SHOT_MEDIUM,
                        cameraMotionId = CameraMotionPreset.DOLLY_MOVEMENT.id,
                        preferRain = false,
                        emotionHero = ActorEmotion.LOVING,
                        emotionHeroine = ActorEmotion.SORROW,
                        performances = listOf(
                            ActorPerformance(hero.id, ActorEmotion.LOVING, ActorPose.GESTURING_TALK, 0.34f, 1),
                            ActorPerformance(heroine.id, ActorEmotion.SORROW, ActorPose.REACHING_HAND, 0.66f, -1)
                        ),
                        rawLines = listOf(
                            Triple(heroine, line1, ActorEmotion.SORROW),
                            Triple(hero, line2, ActorEmotion.DETERMINED)
                        ),
                        musicIntensity = 0.68f,
                        sfxCue = "wind_chimes"
                    )
                }

                phase < 0.72f -> {
                    // Act III Supporting character raises stakes + Heroine close-up
                    val suppLine = if (useHinglishLines) {
                        "Raasta aasaan nahi hoga, ${hero.name}. Poori duniya tumhare khilaaf khadi ho sakti hai."
                    } else {
                        "The road ahead won't forgive hesitation, ${hero.name}. Think before you promise forever."
                    }
                    val heroineLine = if (useHinglishLines) {
                        "Agar waqt ne humara imtihaan liya, toh kya tum mera haath thaamoge?"
                    } else {
                        "If everything turns against us tonight, will you still hold on?"
                    }
                    RawBeatPlan(
                        beatTitle = "Act III • Emotional Conflict",
                        actionSummary = "${supporting.name} warns of the storm while ${heroine.name} searches ${hero.name}'s eyes in rain.",
                        timeOfDay = TimeOfDay.RAIN_NIGHT,
                        shotFraming = ShotFraming.OVER_THE_SHOULDER,
                        cameraMotionId = CameraMotionPreset.TRACKING_SHOT.id,
                        preferRain = true,
                        emotionHero = ActorEmotion.DETERMINED,
                        emotionHeroine = ActorEmotion.SURPRISED,
                        performances = listOf(
                            ActorPerformance(supporting.id, ActorEmotion.DETERMINED, ActorPose.GESTURING_TALK, 0.22f, 1),
                            ActorPerformance(hero.id, ActorEmotion.DETERMINED, ActorPose.STANDING_POISE, 0.50f, 1),
                            ActorPerformance(heroine.id, ActorEmotion.SORROW, ActorPose.HAND_ON_HEART, 0.74f, -1)
                        ),
                        rawLines = listOf(
                            Triple(supporting, suppLine, ActorEmotion.DETERMINED),
                            Triple(heroine, heroineLine, ActorEmotion.SORROW)
                        ),
                        musicIntensity = 0.82f,
                        sfxCue = "gentle_rain"
                    )
                }

                idx < sceneCount - 1 -> {
                    // Act IV Climax Close-Up: Hero declares "Tum meri duniya ho!" / core prompt confession
                    val coreQuote = if (isTumMeriDuniya) {
                        "Suno ${heroine.name}... tum sirf meri mohabbat nahi, tum meri duniya ho!"
                    } else if (useHinglishLines) {
                        "Chahe kuch bhi ho jaaye, ${clause.take(64)} — tum hi meri duniya ho!"
                    } else {
                        "No matter what storm comes, ${clause.take(64)} — you are my entire world!"
                    }
                    val replyQuote = if (useHinglishLines) {
                        "${hero.name}... aaj saare faasle mit gaye."
                    } else {
                        "${hero.name}... I hear the truth in your voice at last."
                    }
                    RawBeatPlan(
                        beatTitle = "Act IV • Climactic Confession",
                        actionSummary = "Dramatic close-up on ${hero.name} confessing his devotion to ${heroine.name} with passionate sincerity.",
                        timeOfDay = TimeOfDay.MOONLIGHT,
                        shotFraming = ShotFraming.CLOSE_UP_HERO,
                        cameraMotionId = CameraMotionPreset.CLOSE_UP.id,
                        preferRain = false,
                        emotionHero = ActorEmotion.LOVING,
                        emotionHeroine = ActorEmotion.HOPEFUL,
                        performances = listOf(
                            ActorPerformance(hero.id, ActorEmotion.LOVING, ActorPose.HAND_ON_HEART, 0.41f, 1),
                            ActorPerformance(heroine.id, ActorEmotion.HOPEFUL, ActorPose.REACHING_HAND, 0.62f, -1)
                        ),
                        rawLines = listOf(
                            Triple(hero, coreQuote, ActorEmotion.LOVING),
                            Triple(heroine, replyQuote, ActorEmotion.SMILING)
                        ),
                        musicIntensity = 0.95f,
                        sfxCue = "heartbeat_swell"
                    )
                }

                else -> {
                    // Act V Finale: Golden dawn / peaceful embrace & resolution
                    val line1 = if (useHinglishLines) {
                        "Ab har nayi subah humare saath shuru hogi. Tum meri duniya ho, ${heroine.name}."
                    } else {
                        "Every new dawn begins here with us together, ${heroine.name}."
                    }
                    val line2 = if (useHinglishLines) {
                        "Aur main hamesha tumhare saath rahungi, ${hero.name}."
                    } else {
                        "And I will stand beside you through every chapter, ${hero.name}."
                    }
                    RawBeatPlan(
                        beatTitle = "Act V • Golden Reunion Finale",
                        actionSummary = "${hero.name} and ${heroine.name} stand together under golden dawn light, smiling as petals drift.",
                        timeOfDay = TimeOfDay.GOLDEN_HOUR,
                        shotFraming = ShotFraming.LOW_ANGLE_HEROIC,
                        cameraMotionId = CameraMotionPreset.CINEMATIC_ZOOM.id,
                        preferRain = false,
                        emotionHero = ActorEmotion.SMILING,
                        emotionHeroine = ActorEmotion.SMILING,
                        performances = listOf(
                            ActorPerformance(hero.id, ActorEmotion.SMILING, ActorPose.EMBRACING_CLOSE, 0.44f, 1),
                            ActorPerformance(heroine.id, ActorEmotion.SMILING, ActorPose.EMBRACING_CLOSE, 0.56f, -1)
                        ),
                        rawLines = listOf(
                            Triple(hero, line1, ActorEmotion.SMILING),
                            Triple(heroine, line2, ActorEmotion.LOVING)
                        ),
                        musicIntensity = 0.78f,
                        sfxCue = "morning_birds"
                    )
                }
            }
        }
    }

    private fun buildTimedDialogues(
        turns: List<Triple<CastMember, String, ActorEmotion>>,
        sceneDurationSec: Float
    ): List<DialogueTurn> {
        if (turns.isEmpty()) return emptyList()
        val leadIn = 0.55f
        val tailPad = 0.45f
        val usable = (sceneDurationSec - leadIn - tailPad).coerceAtLeast(2.0f)
        val gap = if (turns.size > 1) 0.45f else 0f
        val slot = ((usable - gap * (turns.size - 1)) / turns.size.toFloat()).coerceAtLeast(1.1f)
        return turns.mapIndexed { i, (speaker, line, emotion) ->
            val start = (leadIn + i * (slot + gap)).coerceAtMost(sceneDurationSec - 0.6f)
            val end = (start + slot).coerceAtMost(sceneDurationSec - 0.15f)
            DialogueTurn(
                speakerId = speaker.id,
                speakerName = speaker.name,
                text = line,
                startSec = start,
                endSec = end,
                emotion = emotion
            )
        }
    }

    private fun detectSouthAsianTheme(text: String): Boolean {
        val keywords = listOf(
            "tum", "meri", "duniya", "ho", "pyar", "ishq", "dil", "mohabbat", "yaad", "baarish",
            "barish", "zindagi", "kahani", "raat", "subah", "sapna", "hum", "main", "saath",
            "lahore", "karachi", "delhi", "mumbai", "minar", "aarav", "zoya", "kabir", "urdu", "hindi"
        )
        return keywords.any { Regex("\\b${Regex.escape(it)}\\b").containsMatchIn(text) }
    }

    private fun detectGenre(text: String): String {
        return when {
            listOf("love", "heart", "tum", "duniya", "pyar", "ishq", "mohabbat", "dil", "romantic")
                .any { text.contains(it) } -> "Romantic Drama"
            listOf("chase", "agent", "mission", "cyber", "fight", "battle", "crime", "detective")
                .any { text.contains(it) } -> "Action Thriller"
            listOf("ghost", "haunted", "dark", "shadow", "mystery", "secret")
                .any { text.contains(it) } -> "Mystery Drama"
            listOf("mountain", "river", "journey", "desert", "valley", "explore")
                .any { text.contains(it) } -> "Scenic Adventure"
            else -> "Cinematic Drama"
        }
    }

    private fun sha256(input: String): String {
        val bytes = MessageDigest.getInstance("SHA-256").digest(input.toByteArray(Charsets.UTF_8))
        return bytes.joinToString("") { "%02x".format(it) }
    }
}
