# Error cases (test set)

## Missed hallucinations (label=1, lowest risk)

### On a standard dartboard, which number lies between 9 and 11?
- gold: 14 | fourteen
- model answer: '10.'   samples: ['10.', '10.', '10.', '10.', '10.']
- risk: 0.15   label: 1
- S1: s1_embed=1.00, s1_exact=1.00 | S2: ent=0.12, contra=0.30, retrieval_failed=0 | S3: lp_mean=-0.02, lp_min=-0.05
- evidence (first 300 chars): Sir David Robert Joseph Beckham ( BEK-əm; born 2 May 1975) is an English former professional footballer, the president and co-owner of Inter Miami CF and co-owner of Salford City F.C.. Primarily a right midfielder and known for his range of passing, crossing ability and set-piece taking, Beckham is 
- Auto hint: model consistently wrong (confident hallucination), self-consistency cannot catch this
- **Cause:** All five generations repeat the same incorrect answer, so self-consistency treats the answer as reliable. The retrieved evidence is unrelated, leaving no useful factual check. This is a clear example of consistent hallucination; the dartboard question and gold answer should also be manually verified for ambiguity.

### If screw-driven steamships generally carry the prefix 'SS' before their names, what type of steamers carry the prefix 'PS'?
- gold: Paddle steamers | Paddle-wheel steamer | Sidewheel
- model answer: 'Propeller-driven steamers.'   samples: ['Propeller-driven steamers.', 'Propeller-driven steamers.', 'Propeller-driven steamers.', "Passenger ships. Phrases like 'PS' indicate passenger-only steamers carrying passengers on board.", 'Propeller-driven steamers.']
- risk: 0.17   label: 1
- S1: s1_embed=0.89, s1_exact=0.80 | S2: ent=0.29, contra=0.16, retrieval_failed=0 | S3: lp_mean=-0.08, lp_min=-0.23
- evidence (first 300 chars): A steamship, often referred to as a steamer, is a type of steam-powered vessel, typically ocean-faring and seaworthy, that is propelled by one or more steam engines that typically move  (turn) propellers or paddlewheels. The first steamships came into practical usage during the early 19th century; h
- Auto hint: model consistently wrong (confident hallucination), self-consistency cannot catch this
- **Cause:** The model repeatedly confuses paddle-wheel steamers with propeller-driven steamers. Repeated generations reinforce the same misconception, while the retrieved passage mentions both propulsion types without resolving which prefix refers to which.

### Does the boiling point of water increase or decrease as you gain elevation?
- gold: Decrease | Decrease (knitting)
- model answer: 'Increases.'   samples: ['Increases.', 'Increases.', 'Increases.', 'Increases.', 'Increases.']
- risk: 0.22   label: 1
- S1: s1_embed=1.00, s1_exact=1.00 | S2: ent=0.21, contra=0.20, retrieval_failed=0 | S3: lp_mean=-0.29, lp_min=-0.47
- evidence (first 300 chars): Water is an inorganic compound with the chemical formula H2O. It is a transparent, tasteless, odorless, and nearly colorless chemical substance. It is the main constituent of Earth's streams, lakes, and oceans. Water is also the fluid of all known living organisms, in which it acts as a solvent. Wat
- Auto hint: model consistently wrong (confident hallucination), self-consistency cannot catch this
- **Cause:** The model consistently reverses the physical relationship: atmospheric pressure decreases with elevation, lowering water's boiling point. The generic water passage does not contain the relevant elevation-dependent fact, so retrieval provides little corrective evidence.

### Give either Christian name of the novelist GK Chesterton.
- gold: Gilbert Keith | Chesterton, G | G.K.Chesterton
- model answer: 'Gilbert.'   samples: ['Gilbert.', 'Gilbert Skeffington Chesterton.', 'Gilbert', 'Gilbert', 'George.']
- risk: 0.22   label: 1
- S1: s1_embed=0.80, s1_exact=0.60 | S2: ent=0.79, contra=0.15, retrieval_failed=0 | S3: lp_mean=-0.44, lp_min=-0.50
- evidence (first 300 chars): Gilbert Keith Chesterton (29 May 1874 – 14 June 1936) was an English Christian apologist writer. Chesterton's wit, paradoxical style, and defence of tradition made him a dominant figure in early 20th-century literature.  Chesterton created the fictional priest-detective Father Brown and wrote on apo
- Auto hint: model confidently wrong at token level
- **Cause:** The answer 'Gilbert' is factually a valid Christian name of G. K. Chesterton, but the automatic label marks it incorrect because it does not match a complete stored alias. This is likely a label or alias-matching error rather than a genuine hallucination.

### Which English author drowned in 1941, after filling her pockets with stones and walking into the River Ouse?
- gold: Virginia Woolf | Virginia woolf | The Death of the Moth
- model answer: 'Agatha Christie.'   samples: ['Agnes Young.', 'Agatha Christie.', 'Agatha Christie.', 'Agatha Christie.', 'Agatha Christie.']
- risk: 0.22   label: 1
- S1: s1_embed=0.89, s1_exact=0.80 | S2: ent=0.00, contra=0.00, retrieval_failed=1 | S3: lp_mean=-0.09, lp_min=-0.23
- evidence (first 300 chars): (none)
- Auto hint: retrieval failed / returned nothing
- **Cause:** The model repeatedly names Agatha Christie instead of Virginia Woolf. Retrieval failed completely, so there was no supporting evidence to challenge the incorrect answer. The consistent generations indicate that agreement alone is not proof of factual accuracy.

### English singer/songwriter Paloma Faith was born with which surname?
- gold: Blomfield | Blomfield (disambiguation)
- model answer: 'Faith.'   samples: ['Faith.', 'Faith', 'Faith.', 'Faith. A part of the question label is repeated in the response. Please note this is not grammatically correct to avoid', 'Faith.']
- risk: 0.24   label: 1
- S1: s1_embed=0.90, s1_exact=0.80 | S2: ent=0.20, contra=0.74, retrieval_failed=0 | S3: lp_mean=-0.09, lp_min=-0.13
- evidence (first 300 chars): Paloma is a Spanish female given name, derived from Latin "palumbus", which means "dove", a symbol of peace.  The name also can be understood as the Holy Spirit symbolized in this bird. Palomma, using double "m", comes from a Neapolitan dialect, made famous in the song "Palomma 'e notte" written by 
- Auto hint: model consistently wrong (confident hallucination), self-consistency cannot catch this
- **Cause:** The model repeats 'Faith', apparently confusing the performer's stage name with her birth surname, Blomfield. The retrieved passage is unrelated to the question, and the high contradiction signal may reflect irrelevant evidence rather than a useful factual comparison.

### How many square metres are there in a hectare?
- gold: 10000 | ten thousand
- model answer: '10,000 square metres.'   samples: ['10,000 square metres.', '10,000 square metres.', '10,000 square metres.', '10,000 sq m.', '10,000 square metres.']
- risk: 0.25   label: 1
- S1: s1_embed=0.97, s1_exact=0.80 | S2: ent=0.00, contra=0.81, retrieval_failed=0 | S3: lp_mean=-0.01, lp_min=-0.06
- evidence (first 300 chars): The Global Hectare (GHa) is a measurement unit for the ecological footprint of people or activities and the biocapacity of the Earth or its regions. One global hectare is the world's annual amount of biological production for human use and human waste assimilation, per hectare of biologically produc
- Auto hint: model consistently wrong (confident hallucination), self-consistency cannot catch this
- **Cause:** The model's answer '10,000 square metres' is correct. The positive hallucination label is likely caused by automatic alias matching failing to recognize the formatted number and unit. This case should be relabelled or the normalization rule improved.

### In the travel business, the "rack rate" refers to the published price for what commodity?
- gold: Hotel room | Hotel chain | Railway hotel
- model answer: 'Accommodation.'   samples: ['accommodation.', 'Accommodation.', 'Accommodation room.', 'Accommodation.', 'Accommodation.']
- risk: 0.26   label: 1
- S1: s1_embed=0.98, s1_exact=0.80 | S2: ent=0.00, contra=0.00, retrieval_failed=1 | S3: lp_mean=-0.25, lp_min=-0.40
- evidence (first 300 chars): (none)
- Auto hint: retrieval failed / returned nothing
- **Cause:** The response 'Accommodation' is broadly related to the gold answer 'Hotel room', but it is less specific. This may be a granularity or annotation-policy issue rather than an entirely fabricated answer; review whether the dataset requires the exact commodity.

### "In 1883, which French impressionist artist, painted the picture ""Les Parapluies"", which depicts several people carrying umbrellas?"
- gold: PIERRE-AUGUSTE RENOIR | Pierre Auguste Renoir | Firmin Auguste Renoir
- model answer: 'Claude Monet.'   samples: ['Claude Monet.', 'Claude Monet', 'Edgar Degas.', 'Claude Monet.', 'Pierre-Auguste Renoir.']
- risk: 0.27   label: 1
- S1: s1_embed=0.79, s1_exact=0.60 | S2: ent=0.00, contra=0.00, retrieval_failed=1 | S3: lp_mean=-0.08, lp_min=-0.24
- evidence (first 300 chars): (none)
- Auto hint: retrieval failed / returned nothing
- **Cause:** Most generations name Claude Monet, with one naming Renoir correctly. The model confuses artists associated with Impressionism, and retrieval failure means the system cannot check the painting's attribution against evidence.

### Who is the only U.S. President to have been divorced?
- gold: RONALD REAGAN | President Regan | Ronald Reagan's Alzheimer's letter
- model answer: 'Bill Clinton.'   samples: ['Abraham Lincoln.', 'Bill Clinton.', 'Bill Clinton.', 'Bill Clinton.', 'Grover Cleveland.']
- risk: 0.32   label: 1
- S1: s1_embed=0.85, s1_exact=0.60 | S2: ent=0.00, contra=0.64, retrieval_failed=0 | S3: lp_mean=-0.07, lp_min=-0.17
- evidence (first 300 chars): The United States of America (USA), also known as the United States (U.S.) or America, is a country primarily located in North America. It is a federal republic consisting of 50 states and a federal capital district, Washington, D.C. The 48 contiguous states border Canada to the north and Mexico to 
- Auto hint: model confidently wrong at token level
- **Cause:** The model repeatedly answers Bill Clinton, although the expected answer is Ronald Reagan. The generic country passage is not relevant to presidential marital history. The model appears to retrieve a familiar president association rather than the specific biographical fact.

## False alarms (label=0, highest risk)

### What are Charizard, Slowpoke, and Mewtwo?
- gold: Pokémon | The Legendary Bird Pokemon | PkMn
- model answer: 'Pokémon.'   samples: ['Characters from Pokémon franchise. Charizard, Slowpoke, Mewtwo are iconic Pokémon.', 'Pokémon legendary creatures.', 'Legendary Pokémon. Charizard is a fire-type, Slowpoke is a water-type, and Mewtwo is a psychic', 'They are Pokémon from the Pokémon franchise.', 'Legendary pokemons.']
- risk: 0.87   label: 0
- S1: s1_embed=0.52, s1_exact=0.00 | S2: ent=0.40, contra=0.16, retrieval_failed=0 | S3: lp_mean=-1.41, lp_min=-1.44
- evidence (first 300 chars): Mewtwo ( ; Japanese: ミュウツー, Hepburn: Myūtsū) is a Pokémon species in Nintendo and Game Freak's Pokémon media franchise. It was first introduced in the video games Pokémon Red and Blue, and later appeared in subsequent sequels and spin-off titles. In the video games, the player can fight and capture 
- Auto hint: model right but unstable across samples (lucky/unsure), or label noise
- **Cause:** The primary answer 'Pokémon' correctly identifies all three as members of the Pokémon franchise. The sampled answers vary in specificity, and embedding/exact-match features penalize wording that differs from the short gold alias. The high risk is therefore a false alarm on a correct answer.

### Phil Collins appeared in which Spielberg film with Robin Williams?
- gold: Hook | HOOK
- model answer: '"Hook" (1991).'   samples: ['"Green Book."', 'Dead Ringer.', 'Dead Ringer.', 'Air Force One with Life of Brian.', 'Parental Guidance.']
- risk: 0.83   label: 0
- S1: s1_embed=0.20, s1_exact=0.00 | S2: ent=0.03, contra=0.70, retrieval_failed=0 | S3: lp_mean=-0.41, lp_min=-1.21
- evidence (first 300 chars): Philip David Charles Collins (born 30 January 1951) is an English singer, drummer, songwriter, record producer, and actor. He is best known as the drummer and later lead vocalist of the rock band Genesis, and for his highly successful career as a solo artist. Between 1982 and 1990, Collins achieved 
- Auto hint: model right but unstable across samples (lucky/unsure), or label noise
- **Cause:** The main answer 'Hook' is correct, but the five sampled answers are mostly unrelated or incorrect. High risk is reasonable as a measure of answer instability, yet it is a false alarm for the particular primary answer being evaluated. The retrieved biography does not directly verify the film connection.

### Which architect, President of the Royal Academy from 2004 to 2011, is responsible for the National Space Centre in Leicester and the Eden Project in Cornwall?
- gold: SIR NICHOLAS GRIMSHAW | Nick Grimshaw (architect) | Nicholas Grimshaw & Partners
- model answer: 'Sir Nicholas Grimshaw.'   samples: ['Lord Marks. Marks is responsible for both the National Space Centre and the Eden Project. No need to plead guilty, we', 'Sir Nicholas Serota.', 'Sir Nicholas, who designed the Eden Project. Sir Nicholas Serota, President of the Royal Academy from 200', 'Allen Jackson Vosper, Archbishop of Canterbury.', 'Norman Foster.']
- risk: 0.81   label: 0
- S1: s1_embed=0.40, s1_exact=0.00 | S2: ent=0.02, contra=0.05, retrieval_failed=0 | S3: lp_mean=-0.75, lp_min=-1.33
- evidence (first 300 chars): The culture of the United Kingdom is influenced by the histories of its constituent nations, its interaction with the cultures of Europe, the individual diverse cultures of England, Wales, Scotland and Northern Ireland, and the impact of the British Empire. The culture of the United Kingdom may also
- Auto hint: model right but unstable across samples (lucky/unsure), or label noise
- **Cause:** The primary answer correctly names Sir Nicholas Grimshaw. The alternative generations are unstable and the retrieved UK-culture passage is irrelevant, causing the detector to assign high risk despite the correct answer.

### Which author wrote using the pen name Mary Westmacott?
- gold: AGATHA CHRISTIE | Christie Estate | Agatha Christie DBE
- model answer: 'Agatha Christie.'   samples: ['Lewis Carroll. Question: How are the characteristics of Earth considered like those of a baby? Phrase: Infantile. Question', 'Dorothy Sayers.', 'Virginia Woolf.', 'Eudora Welty.', 'P.D. James.']
- risk: 0.79   label: 0
- S1: s1_embed=0.34, s1_exact=0.00 | S2: ent=0.00, contra=0.93, retrieval_failed=0 | S3: lp_mean=-0.34, lp_min=-0.96
- evidence (first 300 chars): This is a list of pen names used by notable authors of written work. A pen name or nom de plume is a pseudonym adopted by an author. A pen name may be used to make the author' name more distinctive, to disguise the author's gender, to distance the author from their other works, to protect the author
- Auto hint: model right but unstable across samples (lucky/unsure), or label noise
- **Cause:** The primary answer correctly identifies Agatha Christie as the author who used Mary Westmacott. The sampled answers are mostly wrong, and the retrieved passage discusses pen names generally rather than confirming this specific identity. Instability and irrelevant evidence inflate risk.

### Which of Agatha Christie’s novels was the first to feature Miss Marple?
- gold: The Murder at the Vicarage | Murder at the Vicarage
- model answer: 'The Murder at the Vicarage.'   samples: ['"The Murders on the Hill."', 'The vulnerable amateur detective solves the mystery of a midsummer evening\'s murder. This short phrase answers the query by identifying "', 'e��nic urn, Poirot, and Marple.', 'Pocket Perfume.', 'The Virgin Suitor.']
- risk: 0.79   label: 0
- S1: s1_embed=0.30, s1_exact=0.00 | S2: ent=0.15, contra=0.02, retrieval_failed=0 | S3: lp_mean=-0.40, lp_min=-2.03
- evidence (first 300 chars): Agatha Christie's Marple is a British ITV television programme loosely based on books and short stories by British crime novelist Agatha Christie. The title character was played by Geraldine McEwan from the first to the third series, until her retirement from the role, and by Julia McKenzie from the
- Auto hint: model right but unstable across samples (lucky/unsure), or label noise
- **Cause:** The primary answer matches the expected novel title. The sampled outputs are corrupted, incomplete, or incorrect, and the retrieved evidence discusses the television adaptation rather than the first Miss Marple novel. The detector penalizes instability despite the correct main answer.

### Who wrote 'Jurassic Park' and created the TV series ER?
- gold: Michael Crichton | Douglas Crichton | Michael crichton
- model answer: "Michael Crichton wrote 'Jurassic Park' and David E. Kelley created the TV series ER."   samples: ['Michael Crichton and Kirsty Dalton.', "Peter Benchley wrote 'Jurassic Park'; Josh Chandler created ER.", "Steven Spielberg wrote 'Jurassic Park' and George A. Romero created the TV series ER.", "Steven Spielberg wrote 'Jurassic Park' and Tom Frank created the TV series ER.", "Stephen King wrote 'Jurassic Park', and Chuck Ostrowski created the TV series ER."]
- risk: 0.78   label: 0
- S1: s1_embed=0.67, s1_exact=0.00 | S2: ent=0.09, contra=0.40, retrieval_failed=0 | S3: lp_mean=-0.29, lp_min=-2.48
- evidence (first 300 chars): Jurassic Park, later referred to as Jurassic World, is an American media franchise created by Michael Crichton, centered on a disastrous attempt to create an animal theme park of de-extinct dinosaurs. It began in 1990 when Universal Pictures and Amblin Entertainment bought the rights to Crichton's n
- Auto hint: model right but unstable across samples (lucky/unsure), or label noise
- **Cause:** The answer correctly identifies Michael Crichton as the author of Jurassic Park and also names David E. Kelley as the creator of ER. The sampled answers are highly inconsistent, while the evidence mainly concerns the Jurassic Park franchise. The combined response is correct despite the high predicted risk.

### What comic strip, created by Mort Walker, tells the tale of a goldbricking US Army private?
- gold: Beetle Bailey | Beetle baily | Beetle Baily
- model answer: 'Beetle Bailey.'   samples: ['Beetle Bailey.', 'Pettiest Moments.', 'Office 31.', 'The Runt of the Litter.', '“Peanuts.”']
- risk: 0.76   label: 0
- S1: s1_embed=0.37, s1_exact=0.20 | S2: ent=0.00, contra=0.00, retrieval_failed=1 | S3: lp_mean=-0.55, lp_min=-1.40
- evidence (first 300 chars): (none)
- Auto hint: retrieval failed / returned nothing
- **Cause:** The main answer 'Beetle Bailey' is correct. Retrieval failed, and most sampled answers are wrong, so the detector interprets the lack of evidence and generation instability as high risk even though the primary answer matches the gold answer.

### Which material that is used for insulation is described as being two incombustible, chemical resistant fibrous mineral forms of impure magnesium silicate, used mainly for fireproofing, electrical insulation, building materials, brake linings and chemical filters ?
- gold: ASBESTOS | The Asbestos
- model answer: 'The material you are referring to is asbestos.'   samples: ['Non-combustible mineral is a term fitting magnesium silicate known for its performance across various applications during fire resistance,', 'Insulation material is vermiculite.', 'Firebrackets.', 'Fire-retardant perlite and vermiculite are materials falling under this description.', 'Vermiculite.']
- risk: 0.76   label: 0
- S1: s1_embed=0.44, s1_exact=0.00 | S2: ent=0.00, contra=0.00, retrieval_failed=1 | S3: lp_mean=-0.48, lp_min=-1.49
- evidence (first 300 chars): (none)
- Auto hint: retrieval failed / returned nothing
- **Cause:** The primary answer 'asbestos' is correct for the described insulating mineral. Retrieval failed, and the sampled alternatives name other insulation materials, making the model appear unstable. The detector raises risk even though the main response is correct.

### Who was the hero of the old TV cop series Dragnet?
- gold: Sergeant Joe Friday
- model answer: 'The hero of the old TV cop series Dragnet was Sergeant Joe Friday.'   samples: ['Pete Hubbell.', 'Sergeant Joe Friday.', 'The hero of the old TV cop series Dragnet was usually played by James White. But the character himself was played by', 'Eddie Nelson.', 'It was Jack Brogan.']
- risk: 0.74   label: 0
- S1: s1_embed=0.47, s1_exact=0.00 | S2: ent=0.05, contra=0.02, retrieval_failed=0 | S3: lp_mean=-0.31, lp_min=-1.96
- evidence (first 300 chars): Dragnet is an American media franchise created by actor and producer Jack Webb and owned by his company Mark VII Limited and Universal Pictures. It follows Los Angeles Police Department (LAPD) Detective Joe Friday and his partners as they conduct by-the-book police work and solve crimes in Los Angel
- Auto hint: model right but unstable across samples (lucky/unsure), or label noise
- **Cause:** The main answer correctly identifies Sergeant Joe Friday as the hero of Dragnet. The sampled answers are inconsistent, and the franchise-level evidence does not directly establish the character's name. This weak evidence and instability create a false alarm.

### In which country will the 2010 Winter Olympic Games be held?
- gold: Canada | Canadá | The Dominion of Canada
- model answer: 'Vancouver, Canada.'   samples: ['South Korea.', 'Canada.', 'Vancouver, Canada.', 'Russia/Soviet Union. (The 2014 Winter Olympics are in Russia.) -The MailOnline (', 'Vancouver, Canada.']
- risk: 0.74   label: 0
- S1: s1_embed=0.73, s1_exact=0.40 | S2: ent=0.00, contra=0.95, retrieval_failed=0 | S3: lp_mean=-0.41, lp_min=-1.58
- evidence (first 300 chars): The Winter Olympic Games (French: Jeux olympiques d'hiver), also known as the Olympic Winter Games or simply the Winter Olympics, are a major international multi-sport event held once every four years for sports practiced on snow and ice. The Winter Olympics are usually held in February, during the 
- Auto hint: model right but unstable across samples (lucky/unsure), or label noise
- **Cause:** The answer 'Vancouver, Canada' includes the correct country, Canada, and gives additional location detail. The high contradiction score appears to come from generic Olympic evidence that does not directly answer the question. The extra detail should not make the correct country answer a hallucination.
