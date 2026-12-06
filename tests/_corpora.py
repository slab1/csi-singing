"""Tiny hand-written training text for language-ID tests (illustrative, not a real corpus)."""
ES = """te quiero mucho mi amor
siempre estaré a tu lado
el corazón me late por ti
no puedo vivir sin tu voz
quiero verte otra vez esta noche
la luna brilla sobre el mar
canta conmigo bajo las estrellas
mi vida es tuya para siempre
nunca me dejes solo en la oscuridad
cuando llega la mañana pienso en ti
dime que me quieres como yo te quiero
el tiempo pasa y sigo esperando
bailemos juntos hasta el amanecer
hoy el cielo es más azul
tus ojos son mi camino
vuelve a mí que te necesito
sueño con tus besos cada noche
la lluvia cae sobre mi ventana
somos dos almas en una canción
llévame contigo donde sea
no hay nada más hermoso que tu sonrisa
por ti daría todo lo que tengo
el viento canta una historia de amor
mañana será un día mejor
guardo tu nombre en mi corazón
camino solo por la ciudad dormida
abrázame fuerte y no me sueltes
las flores se abren cuando tú llegas
esta canción es para ti
todo cambia pero mi amor es el mismo
quédate un poco más conmigo
la vida es una fiesta cuando estás aquí
perdóname por todo lo que dije
tengo miedo de perderte
nadie me entiende como tú
ven y dame tu mano
el mundo gira y yo pienso en ti
vamos a cantar hasta que salga el sol
siento que el destino nos unió
dejaré mi tristeza en el pasado""".splitlines()

EN = """i love you more than words can say
i will always be right by your side
my heart beats only for you
i cannot live without your voice
i want to see you again tonight
the moon is shining over the sea
sing with me under the stars
my life is yours forever
never leave me alone in the dark
when the morning comes i think of you
tell me that you love me like i love you
time goes by and i am still waiting
let us dance together until the dawn
today the sky is so much bluer
your eyes are my way home
come back to me because i need you
i dream of your kisses every night
the rain is falling on my window
we are two souls in one song
take me with you wherever you go
there is nothing more beautiful than your smile
i would give you everything i have
the wind sings a story of love
tomorrow will be a better day
i keep your name inside my heart
i walk alone through the sleeping city
hold me tight and do not let me go
the flowers open when you arrive
this song is for you
everything changes but my love is the same
stay a little longer with me
life is a party when you are here
forgive me for everything i said
i am afraid of losing you
nobody understands me like you do
come and give me your hand
the world keeps turning and i think of you
we will sing until the sun comes up
i feel that destiny brought us together
i will leave my sadness in the past""".splitlines()

# held-out lines (NOT in the training text above)
HELD_ES = ["nunca te dejaré", "mi corazón es tuyo", "jamás me iré de aquí", "las estrellas brillan hoy",
           "yo siempre te querré"]
HELD_EN = ["i will never leave you", "my heart is yours", "the stars are shining tonight",
           "the love of my life", "you are always on my mind"]
