import { useState } from 'react'
import './App.css'

const API = 'http://localhost:8080'

const PROFESSIONS = [
  'administrator', 'artist', 'doctor', 'educator', 'engineer',
  'entertainment', 'executive', 'healthcare', 'homemaker', 'lawyer',
  'librarian', 'marketing', 'none', 'other', 'programmer', 'retired',
  'salesman', 'scientist', 'student', 'technician', 'writer',
]

const GENDERS = ['male', 'female', 'other']

function StarRating({ value, onChange }) {
  const [hover, setHover] = useState(0)
  return (
    <div className="stars">
      {[1, 2, 3, 4, 5].map((star) => (
        <button
          key={star}
          className={`star ${star <= (hover || value) ? 'filled' : ''}`}
          onClick={() => onChange(star)}
          onMouseEnter={() => setHover(star)}
          onMouseLeave={() => setHover(0)}
          type="button"
        >
          ★
        </button>
      ))}
    </div>
  )
}

function UserForm({ onSubmit, loading }) {
  const [gender, setGender] = useState('')
  const [age, setAge] = useState('')
  const [profession, setProfession] = useState('')

  const valid = gender && age && Number(age) > 0 && Number(age) < 120 && profession

  const handleSubmit = (e) => {
    e.preventDefault()
    if (valid) onSubmit({ gender, age: Number(age), profession })
  }

  return (
    <div className="card">
      <h2 className="section-title">Tell us about yourself</h2>
      <p className="section-desc">We'll find the best films for you</p>
      <form onSubmit={handleSubmit}>
        <div className="form-group">
          <label>Gender</label>
          <select value={gender} onChange={(e) => setGender(e.target.value)}>
            <option value="">Select gender...</option>
            {GENDERS.map((g) => (
              <option key={g} value={g}>{g.charAt(0).toUpperCase() + g.slice(1)}</option>
            ))}
          </select>
        </div>
        <div className="form-group">
          <label>Age</label>
          <input
            type="number"
            min="1"
            max="119"
            placeholder="Enter your age"
            value={age}
            onChange={(e) => setAge(e.target.value)}
          />
        </div>
        <div className="form-group">
          <label>Profession</label>
          <select value={profession} onChange={(e) => setProfession(e.target.value)}>
            <option value="">Select profession...</option>
            {PROFESSIONS.map((p) => (
              <option key={p} value={p}>{p.charAt(0).toUpperCase() + p.slice(1)}</option>
            ))}
          </select>
        </div>
        <button className="btn btn-primary" type="submit" disabled={!valid || loading}>
          {loading ? 'Loading...' : 'Find Films →'}
        </button>
      </form>
    </div>
  )
}

function RatingStep({ films, onRate, onSkip, ratings, loading }) {
  const ratedCount = ratings.length

  return (
    <div className="card">
      <h2 className="section-title">Rate films you've seen</h2>
      <p className="section-desc">Rate 3 films so we can personalize recommendations</p>

      <div className="progress-bar-container">
        <div className="progress-bar" style={{ width: `${(ratedCount / 3) * 100}%` }} />
      </div>
      <p className="progress-text">{ratedCount} of 3 films rated</p>

      {films.map((film) => {
        const existingRating = ratings.find((r) => r.film_id === film.id)
        return (
          <div className="film-card" key={film.id}>
            <div className="film-card-body">
              {film.cover_url && (
                <img className="film-poster" src={film.cover_url} alt={film.title} />
              )}
              <div className="film-info">
                <div className="film-header">
                  <span className="film-title">{film.title}</span>
                  <span className="film-badge">{film.genre}</span>
                </div>
                <div className="film-meta">{film.year}</div>
                {existingRating ? (
                  <div className="film-actions">
                    <div className="rated-badge">✓ Rated {existingRating.rating}/5</div>
                  </div>
                ) : ratedCount < 3 ? (
                  <div>
                    <p className="star-label">Rate this film:</p>
                    <div className="film-actions">
                      <StarRating value={0} onChange={(val) => onRate(film.id, val)} />
                      <button className="btn btn-secondary" onClick={() => onSkip(film.id)}>
                        Haven't seen it
                      </button>
                    </div>
                  </div>
                ) : null}
              </div>
            </div>
          </div>
        )
      })}

      {loading && (
        <div className="loading">
          <div className="spinner" />
          <p>Loading more films...</p>
        </div>
      )}
    </div>
  )
}

function Recommendations({ recommendations, onRestart }) {
  return (
    <div className="card">
      <h2 className="section-title">Your Personalized Picks</h2>
      <p className="section-desc">Based on your profile and ratings, we think you'll love these</p>

      {recommendations.map((rec, i) => (
        <div className="rec-card" key={rec.id}>
          <div className="rec-card-body">
            {rec.cover_url && (
              <img className="rec-poster" src={rec.cover_url} alt={rec.title} />
            )}
            <div className="rec-info">
              <div className="rec-rank">#{i + 1} Pick for you</div>
              <div className="rec-title">{rec.title}</div>
              <div className="rec-meta">{rec.year} · {rec.genre}</div>
              <div className="rec-reason">{rec.reason}</div>
            </div>
          </div>
        </div>
      ))}

      <div className="restart-section">
        <button className="btn btn-secondary" onClick={onRestart}>
          ← Start over
        </button>
      </div>
    </div>
  )
}

export default function App() {
  const [step, setStep] = useState(1) // 1=form, 2=rate, 3=results
  const [profile, setProfile] = useState(null)
  const [films, setFilms] = useState([])
  const [ratings, setRatings] = useState([])
  const [excludeIds, setExcludeIds] = useState([])
  const [recommendations, setRecommendations] = useState([])
  const [loading, setLoading] = useState(false)

  const fetchPopularFilms = async (userProfile) => {
    setLoading(true)
    const res = await fetch(`${API}/api/popular-films`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...userProfile, exclude_ids: [] }),
    })
    const data = await res.json()
    setFilms(data.films)
    setExcludeIds(data.films.map((f) => f.id))
    setLoading(false)
  }

  const fetchNextFilm = async (currentExcludeIds) => {
    setLoading(true)
    const res = await fetch(`${API}/api/next-film`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...profile, exclude_ids: currentExcludeIds }),
    })
    const data = await res.json()
    if (data.film) {
      setFilms((prev) => [...prev, data.film])
      setExcludeIds((prev) => [...prev, data.film.id])
    }
    setLoading(false)
  }

  const fetchRecommendations = async (allRatings) => {
    setLoading(true)
    const res = await fetch(`${API}/api/recommendations`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...profile, ratings: allRatings }),
    })
    const data = await res.json()
    setRecommendations(data.recommendations)
    setStep(3)
    setLoading(false)
  }

  const handleFormSubmit = async (userProfile) => {
    setProfile(userProfile)
    await fetchPopularFilms(userProfile)
    setStep(2)
  }

  const handleRate = async (filmId, rating) => {
    const newRatings = [...ratings, { film_id: filmId, rating }]
    setRatings(newRatings)

    if (newRatings.length >= 3) {
      await fetchRecommendations(newRatings)
    }
  }

  const handleSkip = async (filmId) => {
    const newExclude = [...excludeIds, filmId]
    setExcludeIds(newExclude)
    // Remove skipped film from visible list
    setFilms((prev) => prev.filter((f) => f.id !== filmId))
    await fetchNextFilm(newExclude)
  }

  const handleRestart = () => {
    setStep(1)
    setProfile(null)
    setFilms([])
    setRatings([])
    setExcludeIds([])
    setRecommendations([])
  }

  return (
    <>
      <h1 className="app-title">Film Recommender</h1>
      <p className="app-subtitle">AI-powered movie recommendations tailored to you</p>

      <div className="stepper">
        <div className={`step ${step === 1 ? 'active' : step > 1 ? 'done' : ''}`}>
          <span className="step-number">{step > 1 ? '✓' : '1'}</span> Profile
        </div>
        <div className={`step ${step === 2 ? 'active' : step > 2 ? 'done' : ''}`}>
          <span className="step-number">{step > 2 ? '✓' : '2'}</span> Rate
        </div>
        <div className={`step ${step === 3 ? 'active' : ''}`}>
          <span className="step-number">3</span> Results
        </div>
      </div>

      {step === 1 && <UserForm onSubmit={handleFormSubmit} loading={loading} />}
      {step === 2 && (
        <RatingStep
          films={films}
          onRate={handleRate}
          onSkip={handleSkip}
          ratings={ratings}
          loading={loading}
        />
      )}
      {step === 3 && <Recommendations recommendations={recommendations} onRestart={handleRestart} />}
    </>
  )
}
